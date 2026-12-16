"""GPU-backed functional checks for small, deterministic traffic networks.

Set ``LPSIM_SIMULATOR_BIN`` to a built binary, or ``LPSIM_DOCKER_IMAGE`` to a
runtime image containing ``/lpsim/build/lpsim``. These cases are skipped when
neither is configured so the host-only CI suite remains runnable without GPU
hardware.
"""

from __future__ import annotations

import csv
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "viz"))


def _write_scenario(
    root: Path,
    nodes: list[tuple[int, float, float]],
    edges: list[tuple[int, int, int, float, int, float]],
    trips: list[tuple[float, int, int]],
    *,
    end_hour: float = 6.0,
    live_viz: bool = False,
) -> Path:
    network = root / "data" / "networks" / "correctness"
    network.mkdir(parents=True)

    with (network / "nodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["osmid", "x", "y", "ref", "highway", "index"])
        for node_id, x, y in nodes:
            writer.writerow([node_id, x, y, "", "", node_id])

    with (network / "edges.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["uniqueid", "osmid_u", "osmid_v", "length", "lanes", "speed_mph", "u", "v"]
        )
        for edge_id, u, v, length, lanes, speed_mph in edges:
            writer.writerow([edge_id, u, v, length, lanes, speed_mph, u, v])

    with (network / "od_demand.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dep_time", "origin", "destination"])
        writer.writerows(trips)

    options = root / "data" / "command_line_options.ini"
    options.parent.mkdir(parents=True, exist_ok=True)
    options.write_text(
        "\n".join(
            [
                "[General]",
                "GUI=false",
                "USE_CPU=false",
                "NETWORK_PATH=data/networks/correctness/",
                "USE_SP_ROUTING=true",
                "USE_JOHNSON_ROUTING=false",
                "USE_PREV_PATHS=false",
                "LIMIT_NUM_PEOPLE=-1",
                "ADD_RANDOM_PEOPLE=false",
                "NUM_PASSES=1",
                "TIME_STEP=0.5",
                "START_HR=5",
                f"END_HR={end_hour}",
                "OD_DEMAND_FILENAME=od_demand.csv",
                "SHOW_BENCHMARKS=false",
                "REROUTE_INCREMENT=0",
                "NUM_GPUS=1",
                f"LIVE_VIZ={'true' if live_viz else 'false'}",
                "LIVE_VIZ_FILE=live_frames.lpf",
                "LIVE_VIZ_INTERVAL_S=5",
                "LIVE_VIZ_MAX_FPS=0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return network


def _run_simulation(root: Path) -> str:
    binary = os.environ.get("LPSIM_SIMULATOR_BIN")
    image = os.environ.get("LPSIM_DOCKER_IMAGE")
    if binary:
        command = [str(Path(binary).expanduser().resolve())]
    elif image:
        docker = shutil.which("docker")
        if docker is None:
            pytest.skip("docker is required when LPSIM_DOCKER_IMAGE is set")
        command = [
            docker,
            "run",
            "--rm",
            "--gpus",
            "all",
            "-v",
            f"{root.resolve()}:/work",
            "-w",
            "/work",
            image,
            "/lpsim/build/lpsim",
        ]
    else:
        pytest.skip(
            "GPU simulation tests require LPSIM_SIMULATOR_BIN or LPSIM_DOCKER_IMAGE"
        )

    result = subprocess.run(
        command,
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, (
        f"simulator exited with {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    assert "Simulation Ended" in output
    return output


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _diamond_network() -> tuple[
    list[tuple[int, float, float]],
    list[tuple[int, int, int, float, int, float]],
]:
    # Node 4 is destination-only: this also exercises a sink vertex in the
    # default partition assignment.
    nodes = [
        (0, -122.40, 37.70),
        (1, -122.39, 37.71),
        (2, -122.39, 37.69),
        (3, -122.38, 37.70),
        (4, -122.37, 37.70),
    ]
    edges = [
        (100, 0, 1, 100.0, 1, 30.0),
        (101, 1, 4, 100.0, 1, 30.0),
        (200, 0, 2, 100.0, 1, 30.0),
        (201, 2, 4, 500.0, 1, 30.0),
        (300, 0, 3, 100.0, 1, 30.0),
        (301, 3, 4, 200.0, 1, 30.0),
    ]
    return nodes, edges


def test_routes_complete_and_departures_at_window_end_remain_waiting(
    tmp_path: Path,
) -> None:
    nodes, edges = _diamond_network()
    _write_scenario(
        tmp_path,
        nodes,
        edges,
        [(18000.0, 0, 4), (18001.0, 0, 4), (21599.9, 0, 4)],
    )

    _run_simulation(tmp_path)

    people = _read_rows(tmp_path / "0_people5to6.csv")
    assert len(people) == 3

    completed = people[:2]
    assert all(int(person["active"]) == 2 for person in completed)
    assert all(int(person["path_length_cpu"]) == 2 for person in completed)
    assert all(int(person["path_length_gpu"]) == 2 for person in completed)
    assert all(
        float(person["distance"]) == pytest.approx(200.0) for person in completed
    )
    assert all(float(person["num_steps"]) > 0.0 for person in completed)

    routes = (tmp_path / "0_route5to6.csv").read_text(encoding="utf-8").splitlines()
    assert routes[1].endswith(":[100,101]:200")
    assert routes[2].endswith(":[100,101]:200")

    waiting = people[2]
    assert int(waiting["active"]) == 0
    assert float(waiting["distance"]) == 0.0
    assert float(waiting["num_steps"]) == 0.0
    assert float(waiting["last_time_simulated"]) == 0.0


def test_fractional_simulation_window_does_not_run_past_end(tmp_path: Path) -> None:
    nodes = [(0, -122.40, 37.70), (1, -122.39, 37.70)]
    edges = [(100, 0, 1, 1000.0, 1, 30.0)]
    _write_scenario(
        tmp_path,
        nodes,
        edges,
        [(18355.0, 0, 1)],
        end_hour=5.1,
    )

    _run_simulation(tmp_path)

    people = _read_rows(tmp_path / "0_people5to5.csv")
    assert len(people) == 1
    assert int(people[0]["active"]) == 1
    assert float(people[0]["last_time_simulated"]) <= 18359.5


def test_empty_demand_completes_with_empty_outputs_and_finite_summary(
    tmp_path: Path,
) -> None:
    nodes = [(0, -122.40, 37.70), (1, -122.39, 37.70)]
    edges = [(100, 0, 1, 100.0, 1, 30.0)]
    _write_scenario(tmp_path, nodes, edges, [])

    output = _run_simulation(tmp_path)

    assert "nan" not in output.lower()
    assert _read_rows(tmp_path / "0_people5to6.csv") == []
    assert _read_rows(tmp_path / "0_route5to6.csv") == []


def test_live_viz_emits_only_known_occupied_segments(tmp_path: Path) -> None:
    from frame_format import FrameDecoder

    nodes, edges = _diamond_network()
    _write_scenario(
        tmp_path,
        nodes,
        edges,
        [(18000.0, 0, 4)],
        live_viz=True,
    )

    _run_simulation(tmp_path)

    frames = FrameDecoder().feed((tmp_path / "live_frames.lpf").read_bytes())
    assert frames
    assert [frame["t"] for frame in frames] == sorted(frame["t"] for frame in frames)
    occupied_ids = {
        edge_id for frame in frames for edge_id, _ in frame.get("segments", [])
    }
    assert occupied_ids
    assert occupied_ids <= {edge[0] for edge in edges}
    assert all(
        math.isfinite(speed)
        for frame in frames
        for _, speed in frame.get("segments", [])
    )
