from __future__ import annotations

import csv
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "viz"))

from server import load_network_geojson


def _write_network(root: Path, *, geometry_rows: list[tuple] | None = None) -> Path:
    network = root / "network"
    network.mkdir()
    with (network / "nodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["osmid", "x", "y", "ref", "highway", "index"])
        writer.writerows(
            [
                [0, 0.0, 0.0, "", "", 0],
                [1, 2.0, 0.0, "", "", 1],
                [2, 4.0, 0.0, "", "", 2],
            ]
        )
    with (network / "edges.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["uniqueid", "osmid_u", "osmid_v", "length", "lanes", "speed_mph", "u", "v"]
        )
        writer.writerows(
            [
                [10, 0, 1, 2.0, 1, 30.0, 0, 1],
                [20, 1, 2, 2.0, 1, 30.0, 1, 2],
            ]
        )
    if geometry_rows is not None:
        with (network / "edge_geometry.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(["uniqueid", "seq", "lon", "lat"])
            writer.writerows(geometry_rows)
    return network


def test_load_network_geojson_uses_ordered_shape_points(tmp_path: Path) -> None:
    network = _write_network(
        tmp_path,
        geometry_rows=[
            (10, 1, 1.0, 1.0),
            (10, 2, 2.0, 0.0),
            (10, 0, 0.0, 0.0),
            (99, 0, 9.0, 9.0),
        ],
    )

    features = load_network_geojson(str(network))["features"]
    coordinates = {
        feature["properties"]["id"]: feature["geometry"]["coordinates"]
        for feature in features
    }

    assert coordinates[10] == [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]
    assert coordinates[20] == [[2.0, 0.0], [4.0, 0.0]]


def test_load_network_geojson_falls_back_to_endpoints_without_shapes(
    tmp_path: Path,
) -> None:
    network = _write_network(tmp_path)

    features = load_network_geojson(str(network))["features"]
    assert [feature["geometry"]["coordinates"] for feature in features] == [
        [[0.0, 0.0], [2.0, 0.0]],
        [[2.0, 0.0], [4.0, 0.0]],
    ]
