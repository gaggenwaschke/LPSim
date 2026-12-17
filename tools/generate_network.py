#!/usr/bin/env python3
# ruff: noqa: UP045 -- pyproject supports Python 3.8, before PEP 604 types.
"""Generate a current-schema LPSim road network from OpenStreetMap data.

The exporter accepts a live OSM place/bounding-box query or an offline GraphML
file. It normalizes OSM attributes, reduces the MultiDiGraph to the single-edge
``(u, v)`` representation used by LPSim, assigns dense integer identifiers, and
writes ``nodes.csv`` and ``edges.csv``. Curved edges also preserve their
intermediate OSM coordinates in ``edge_geometry.csv`` when shape points are
available.
"""

from __future__ import annotations

import argparse
import ast
import csv
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from tqdm import tqdm

KPH_PER_MPH = 1.609344
MPS_PER_MPH = 0.44704
NUMBER_PATTERN = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")

NODE_COLUMNS = ["osmid", "x", "y", "ref", "highway", "index"]
EDGE_COLUMNS = [
    "uniqueid",
    "osmid_u",
    "osmid_v",
    "length",
    "lanes",
    "speed_mph",
    "highway",
    "u",
    "v",
]
GEOMETRY_COLUMNS = ["uniqueid", "seq", "lon", "lat"]

REGIONAL_SPEED_LIMITS_KPH = {
    "germany": {
        "motorway": 130,
        "motorway_link": 80,
        "trunk": 100,
        "trunk_link": 80,
        "primary": 100,
        "primary_link": 80,
        "secondary": 100,
        "secondary_link": 80,
        "tertiary": 100,
        "tertiary_link": 80,
        "unclassified": 100,
        "residential": 50,
        "living_street": 10,
        "service": 30,
    },
}


@dataclass(frozen=True)
class NormalizedEdge:
    """One edge after OSM attributes have been normalized."""

    osmid_u: int
    osmid_v: int
    length: float
    lanes: int
    speed_mph: float
    highway: str
    source_key: str
    geometry: tuple[tuple[float, float], ...] = ()

    @property
    def free_flow_time_seconds(self) -> float:
        return self.length / (self.speed_mph * MPS_PER_MPH)

    @property
    def selection_rank(self) -> tuple[float, float, float, str]:
        """Deterministic policy for reducing parallel OSM edges."""

        return (
            self.free_flow_time_seconds,
            self.length,
            -self.speed_mph,
            self.source_key,
        )


def _require_networkx() -> Any:
    try:
        import networkx as nx
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Network generation dependencies are missing. "
            "Install them with: uv sync --locked --extra network"
        ) from error
    return nx


def _require_osmnx() -> Any:
    try:
        import osmnx as ox
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Live OpenStreetMap downloads require OSMnx. "
            "Install it with: uv sync --locked --extra network"
        ) from error
    return ox


def _flatten_attribute(value: Any) -> list[Any]:
    """Turn OSM scalar/list/list-like-string attributes into scalar tokens."""

    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, set):
        value = sorted(value, key=str)
    if isinstance(value, (list, tuple)):
        flattened: list[Any] = []
        for item in value:
            flattened.extend(_flatten_attribute(item))
        return flattened
    if not isinstance(value, str):
        return [value]

    text = value.strip()
    if not text:
        return []

    if text[:1] in "[(" and text[-1:] in ")]":
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            parsed = None
        if parsed is not None and parsed != value:
            return _flatten_attribute(parsed)

    return [part.strip() for part in re.split(r"[;,|]", text) if part.strip()]


def _first_positive_number(value: Any) -> Optional[float]:
    for token in _flatten_attribute(value):
        match = NUMBER_PATTERN.search(str(token))
        if match is None:
            continue
        number = float(match.group())
        if math.isfinite(number) and number > 0:
            return number
    return None


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "-1"}


def _parse_lanes(value: Any, default_lanes: int, oneway: bool) -> int:
    explicit_value = _first_positive_number(value)
    if explicit_value is None:
        return default_lanes

    lane_count = max(1, round(explicit_value))
    if not oneway:
        # OSM's lanes tag normally describes both directions on two-way ways.
        lane_count = max(1, math.ceil(lane_count / 2))
    return lane_count


def _speed_tokens_to_mph(value: Any, default_unit: str) -> list[float]:
    speeds: list[float] = []
    for token in _flatten_attribute(value):
        text = str(token).strip().lower()
        match = NUMBER_PATTERN.search(text)
        if match is None:
            continue
        speed = float(match.group())
        if not math.isfinite(speed) or speed <= 0:
            continue

        is_mph = "mph" in text or default_unit == "mph"
        speeds.append(speed if is_mph else speed / KPH_PER_MPH)
    return speeds


def _primary_highway_class(value: Any, region_limits: Optional[dict[str, float]]) -> str:
    tokens = [str(token).strip().lower() for token in _flatten_attribute(value)]
    if region_limits:
        for token in tokens:
            if token in region_limits:
                return token
    return tokens[0] if tokens else ""


def _parse_speed_mph(
    edge_data: dict[str, Any],
    default_speed_kph: Optional[float],
    highway: str = "",
    region_limits: Optional[dict[str, float]] = None,
) -> float:
    candidates = (
        (edge_data.get("speed_mph"), "mph"),
        (edge_data.get("speed_kph"), "kph"),
        # Per OSM tagging conventions, numeric maxspeed values without a unit
        # are kilometres per hour. Explicit "mph" strings remain mph.
        (edge_data.get("maxspeed"), "kph"),
    )
    for value, default_unit in candidates:
        speeds = _speed_tokens_to_mph(value, default_unit)
        if speeds:
            return sum(speeds) / len(speeds)
    highway_class = _primary_highway_class(highway, region_limits)
    if region_limits is not None and highway_class in region_limits:
        return region_limits[highway_class] / KPH_PER_MPH
    if default_speed_kph is not None:
        return default_speed_kph / KPH_PER_MPH
    raise ValueError(
        "no explicit OSM speed and no fallback speed for highway class "
        f"{highway_class or '<missing>'}"
    )


def _stringify_attribute(value: Any) -> str:
    values = _flatten_attribute(value)
    return ";".join(str(item) for item in values)


def _format_float(value: float, decimal_places: int) -> str:
    text = f"{value:.{decimal_places}f}".rstrip("0").rstrip(".")
    return text if text not in {"", "-0"} else "0"


def _coordinate_pair(value: Any) -> Optional[tuple[float, float]]:
    if isinstance(value, str):
        tokens = value.replace(",", " ").split()
        if len(tokens) < 2:
            return None
        try:
            x, y = float(tokens[0]), float(tokens[1])
        except ValueError:
            return None
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            x, y = float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
    else:
        return None
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return (x, y)


def _wkt_coordinates(text: str) -> tuple[tuple[float, float], ...]:
    upper = text.upper()
    if "LINESTRING" not in upper:
        return ()
    coordinates: list[tuple[float, float]] = []
    for group in re.findall(r"\(([^()]+)\)", text):
        for point in group.split(","):
            pair = _coordinate_pair(point)
            if pair is not None:
                coordinates.append(pair)
    return tuple(coordinates)


def _coerce_geometry_coordinates(value: Any) -> tuple[tuple[float, float], ...]:
    if value is None:
        return ()
    if isinstance(value, float) and math.isnan(value):
        return ()

    geom_type = getattr(value, "geom_type", None)
    if geom_type == "LineString":
        coordinates: list[tuple[float, float]] = []
        for point in value.coords:
            pair = _coordinate_pair(point)
            if pair is not None:
                coordinates.append(pair)
        return tuple(coordinates)
    if isinstance(geom_type, str) and geom_type.startswith("MultiLineString"):
        coordinates = []
        for line in value.geoms:
            coordinates.extend(_coerce_geometry_coordinates(line))
        return tuple(coordinates)
    if geom_type is not None:
        return ()

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ()
        if text[:1] in "[(":
            try:
                parsed = ast.literal_eval(text)
            except (SyntaxError, ValueError):
                parsed = None
            if parsed is not None and parsed != value:
                return _coerce_geometry_coordinates(parsed)
        return _wkt_coordinates(text)

    if isinstance(value, (list, tuple)):
        coordinates = []
        for item in value:
            if (
                isinstance(item, (list, tuple))
                and len(item) >= 2
                and all(isinstance(number, (int, float)) for number in item[:2])
            ):
                pair = _coordinate_pair(item)
                if pair is not None:
                    coordinates.append(pair)
            else:
                coordinates.extend(_coerce_geometry_coordinates(item))
        return tuple(coordinates)
    return ()


def _load_graphml(path: Path) -> Any:
    if not path.is_file():
        raise ValueError(f"GraphML file does not exist: {path}")

    nx = _require_networkx()
    try:
        with tqdm(
            total=0,
            desc="Reading GraphML",
            bar_format="{desc}: {elapsed} elapsed",
        ):
            graph = nx.read_graphml(path, node_type=int, force_multigraph=True)
    except (OSError, ValueError, nx.NetworkXError) as error:
        raise ValueError(f"Unable to read GraphML file {path}: {error}") from error
    return nx.MultiDiGraph(graph)


def _download_graph(
    place: Optional[str],
    bbox: Optional[Sequence[float]],
    network_type: str,
) -> Any:
    ox = _require_osmnx()
    if place is not None:
        return ox.graph.graph_from_place(
            place,
            network_type=network_type,
            simplify=True,
            retain_all=True,
        )
    if bbox is not None:
        return ox.graph.graph_from_bbox(
            tuple(bbox),
            network_type=network_type,
            simplify=True,
            retain_all=True,
        )
    raise ValueError("one of --place, --bbox, or --graphml is required")


def _remove_unusable_edges(graph: Any) -> int:
    unusable: list[tuple[Any, Any, Any]] = []
    for source, target, key, data in tqdm(
        graph.edges(keys=True, data=True),
        total=graph.number_of_edges(),
        desc="Checking edges",
        unit="edge",
    ):
        length = _first_positive_number(data.get("length"))
        if source == target or length is None:
            unusable.append((source, target, key))
            continue
        data["_lpsim_length"] = length

    graph.remove_edges_from(unusable)
    graph.remove_nodes_from(list(_isolated_nodes(graph)))
    return len(unusable)


def _isolated_nodes(graph: Any) -> Iterable[Any]:
    return (node for node, degree in graph.degree() if degree == 0)


def _select_component(graph: Any, connectivity: str) -> Any:
    nx = _require_networkx()
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        raise ValueError("the source graph contains no usable road edges")

    if connectivity == "all":
        return graph.copy()
    if connectivity == "strong":
        components = nx.strongly_connected_components(graph)
    elif connectivity == "weak":
        components = nx.weakly_connected_components(graph)
    else:
        raise ValueError(f"unsupported connectivity mode: {connectivity}")

    largest = max(
        tqdm(components, desc="Selecting largest component", unit="component"),
        key=lambda component: (len(component), -min(map(int, component))),
    )
    return graph.subgraph(largest).copy()


def _validate_node_coordinates(graph: Any) -> None:
    for osmid, data in tqdm(
        graph.nodes(data=True),
        total=graph.number_of_nodes(),
        desc="Validating nodes",
        unit="node",
    ):
        try:
            x = float(data["x"])
            y = float(data["y"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"node {osmid} is missing numeric x/y coordinates"
            ) from error
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"node {osmid} has non-finite x/y coordinates")


def _normalized_edges(
    graph: Any,
    default_speed_kph: Optional[float],
    default_lanes: int,
    region_limits: Optional[dict[str, float]] = None,
) -> list[NormalizedEdge]:
    selected: dict[tuple[int, int], NormalizedEdge] = {}

    for source, target, key, data in tqdm(
        graph.edges(keys=True, data=True),
        total=graph.number_of_edges(),
        desc="Normalizing edges",
        unit="edge",
    ):
        highway = _stringify_attribute(data.get("highway"))
        edge = NormalizedEdge(
            osmid_u=int(source),
            osmid_v=int(target),
            length=float(data["_lpsim_length"]),
            lanes=_parse_lanes(
                data.get("lanes"),
                default_lanes,
                _as_bool(data.get("oneway", True)),
            ),
            speed_mph=_parse_speed_mph(
                data,
                default_speed_kph,
                highway,
                region_limits,
            ),
            highway=highway,
            source_key=str(key),
            geometry=_coerce_geometry_coordinates(data.get("geometry")),
        )
        pair = (edge.osmid_u, edge.osmid_v)
        previous = selected.get(pair)
        if previous is None or edge.selection_rank < previous.selection_rank:
            selected[pair] = edge

    return list(selected.values())


def _edge_shape(
    edge: NormalizedEdge,
    node_data: dict[int, dict[str, Any]],
) -> tuple[tuple[float, float], ...]:
    coordinates = edge.geometry
    if len(coordinates) <= 2:
        return ()
    source = (float(node_data[edge.osmid_u]["x"]), float(node_data[edge.osmid_u]["y"]))
    target = (float(node_data[edge.osmid_v]["x"]), float(node_data[edge.osmid_v]["y"]))

    def squared_distance(
        first: tuple[float, float], second: tuple[float, float]
    ) -> float:
        return (first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2

    forward = squared_distance(coordinates[0], source) + squared_distance(
        coordinates[-1], target
    )
    backward = squared_distance(coordinates[0], target) + squared_distance(
        coordinates[-1], source
    )
    if backward < forward:
        coordinates = tuple(reversed(coordinates))
    return coordinates


def _write_network(
    graph: Any,
    edges: list[NormalizedEdge],
    output: Path,
) -> None:
    osmids = sorted((int(node) for node in graph.nodes()), key=int)
    node_indices = {osmid: index for index, osmid in enumerate(osmids)}
    node_data = {int(node): data for node, data in graph.nodes(data=True)}

    output.mkdir(parents=True, exist_ok=True)
    nodes_path = output / "nodes.csv"
    edges_path = output / "edges.csv"

    with nodes_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=NODE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for osmid in tqdm(osmids, desc="Writing nodes", unit="node", total=len(osmids)):
            data = node_data[osmid]
            writer.writerow(
                {
                    "osmid": osmid,
                    "x": _format_float(float(data["x"]), 10),
                    "y": _format_float(float(data["y"]), 10),
                    "ref": _stringify_attribute(data.get("ref")),
                    "highway": _stringify_attribute(data.get("highway")),
                    "index": node_indices[osmid],
                }
            )

    ordered_edges = sorted(
        edges,
        key=lambda edge: (
            node_indices[edge.osmid_u],
            node_indices[edge.osmid_v],
            edge.selection_rank,
        ),
    )
    with edges_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=EDGE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for unique_id, edge in tqdm(
            enumerate(ordered_edges),
            desc="Writing edges",
            unit="edge",
            total=len(ordered_edges),
        ):
            writer.writerow(
                {
                    "uniqueid": unique_id,
                    "osmid_u": edge.osmid_u,
                    "osmid_v": edge.osmid_v,
                    "length": _format_float(edge.length, 3),
                    "lanes": edge.lanes,
                    "speed_mph": _format_float(edge.speed_mph, 6),
                    "highway": edge.highway,
                    "u": node_indices[edge.osmid_u],
                    "v": node_indices[edge.osmid_v],
                }
            )

    geometry_path = output / "edge_geometry.csv"
    shapes = [
        (unique_id, shape)
        for unique_id, edge in enumerate(ordered_edges)
        if (shape := _edge_shape(edge, node_data))
    ]
    if shapes:
        with geometry_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=GEOMETRY_COLUMNS, lineterminator="\n"
            )
            writer.writeheader()
            for unique_id, shape in tqdm(
                shapes, desc="Writing geometry", unit="edge", total=len(shapes)
            ):
                for seq, (lon, lat) in enumerate(shape):
                    writer.writerow(
                        {
                            "uniqueid": unique_id,
                            "seq": seq,
                            "lon": _format_float(lon, 10),
                            "lat": _format_float(lat, 10),
                        }
                    )
    else:
        geometry_path.unlink(missing_ok=True)


def generate_network(
    graph: Any,
    output: Path,
    connectivity: str = "strong",
    default_speed_kph: Optional[float] = None,
    default_lanes: int = 1,
    region: Optional[str] = None,
) -> tuple[int, int]:
    """Normalize a graph and write LPSim CSV files.

    Returns the number of exported nodes and directed edges.
    """

    if region is not None and default_speed_kph is not None:
        raise ValueError(
            "--region and --default-speed-kph are mutually exclusive; "
            "supply only one"
        )
    region_limits: Optional[dict[str, float]] = None
    if region is not None:
        if region not in REGIONAL_SPEED_LIMITS_KPH:
            raise ValueError(f"unknown region: {region}")
        region_limits = REGIONAL_SPEED_LIMITS_KPH[region]
    else:
        if default_speed_kph is None:
            default_speed_kph = 40.0
        if not math.isfinite(default_speed_kph) or default_speed_kph <= 0:
            raise ValueError("--default-speed-kph must be a positive finite number")
    if default_lanes < 1:
        raise ValueError("--default-lanes must be at least 1")

    graph = graph.copy()
    dropped_edges = _remove_unusable_edges(graph)
    graph = _select_component(graph, connectivity)
    _validate_node_coordinates(graph)
    edges = _normalized_edges(
        graph, default_speed_kph, default_lanes, region_limits
    )
    if not edges:
        raise ValueError("the selected component contains no exportable road edges")

    _write_network(graph, edges, output)
    print(
        f"Generated LPSim network: {graph.number_of_nodes():,} nodes, "
        f"{len(edges):,} directed edges -> {output}"
    )
    if dropped_edges:
        print(f"Dropped {dropped_edges:,} self-loop or invalid-length edges")
    return graph.number_of_nodes(), len(edges)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate current-schema LPSim network CSVs from OpenStreetMap"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--place", help="OSM place query, e.g. 'Berkeley, California, USA'"
    )
    source.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("LEFT", "BOTTOM", "RIGHT", "TOP"),
        help="OSM bounding box in longitude/latitude order",
    )
    source.add_argument("--graphml", type=Path, help="Offline GraphML input file")

    parser.add_argument(
        "--output", type=Path, required=True, help="Output network directory"
    )
    parser.add_argument(
        "--network-type",
        default="drive",
        help="OSMnx network type for live downloads (default: drive)",
    )
    parser.add_argument(
        "--connectivity",
        choices=["strong", "weak", "all"],
        default="strong",
        help="Component selection before export (default: strong)",
    )
    parser.add_argument(
        "--default-speed-kph",
        type=float,
        default=None,
        help=(
            "Fallback speed for edges without maxspeed (default: 40). "
            "Mutually exclusive with --region."
        ),
    )
    parser.add_argument(
        "--region",
        choices=sorted(REGIONAL_SPEED_LIMITS_KPH),
        default=None,
        help=(
            "Use regional default speed limits by OSM highway class instead "
            "of --default-speed-kph."
        ),
    )
    parser.add_argument(
        "--default-lanes",
        type=int,
        default=1,
        help="Fallback per-direction lane count (default: 1)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.region is not None and args.default_speed_kph is not None:
        parser.error(
            "--region and --default-speed-kph are mutually exclusive; "
            "supply only one"
        )
    try:
        if args.graphml is not None:
            graph = _load_graphml(args.graphml)
        else:
            with tqdm(
                total=0,
                desc="Downloading OSM graph",
                bar_format="{desc}: {elapsed} elapsed",
            ):
                graph = _download_graph(args.place, args.bbox, args.network_type)
        generate_network(
            graph,
            output=args.output,
            connectivity=args.connectivity,
            default_speed_kph=args.default_speed_kph,
            default_lanes=args.default_lanes,
            region=args.region,
        )
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
