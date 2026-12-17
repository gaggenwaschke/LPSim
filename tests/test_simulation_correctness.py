"""GPU-backed functional checks for small, deterministic traffic networks.

Set ``LPSIM_SIMULATOR_BIN`` to a built binary, or ``LPSIM_DOCKER_IMAGE`` to a
runtime image containing ``/lpsim/build/lpsim``. These cases are skipped when
neither is configured so the host-only CI suite remains runnable without GPU
hardware.
"""

from __future__ import annotations

import csv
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
    use_cpu: bool = False,
    live_viz_interval_s: float = 5.0,
    num_gpus: int = 1,
    partitions: list[int] | None = None,
    node_highway: dict[int, str] | None = None,
    edge_highway: dict[tuple[int, int], str] | None = None,
    reroute_increment: int = 0,
) -> Path:
    network = root / "data" / "networks" / "correctness"
    network.mkdir(parents=True)

    with (network / "nodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["osmid", "x", "y", "ref", "highway", "index"])
        for node_id, x, y in nodes:
            highway = (node_highway or {}).get(node_id, "")
            writer.writerow([node_id, x, y, "", highway, node_id])

    with (network / "edges.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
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
        )
        for edge_id, u, v, length, lanes, speed_mph in edges:
            highway = (edge_highway or {}).get((u, v), "")
            writer.writerow(
                [edge_id, u, v, length, lanes, speed_mph, highway, u, v]
            )

    with (network / "od_demand.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dep_time", "origin", "destination"])
        writer.writerows(trips)
    if partitions is not None:
        (network / "partitions.txt").write_text(
            "".join(f"{partition}\n" for partition in partitions),
            encoding="utf-8",
        )

    options = root / "data" / "command_line_options.ini"
    options.parent.mkdir(parents=True, exist_ok=True)
    options.write_text(
        "\n".join(
            [
                "[General]",
                "GUI=false",
                f"USE_CPU={'true' if use_cpu else 'false'}",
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
                f"REROUTE_INCREMENT={reroute_increment}",
                f"NUM_GPUS={num_gpus}",
                f"LIVE_VIZ={'true' if live_viz else 'false'}",
                "LIVE_VIZ_FILE=live_frames.lpf",
                f"LIVE_VIZ_INTERVAL_S={live_viz_interval_s}",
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


def _visible_gpu_count() -> int:
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_visible_devices is not None:
        devices = [
            device for device in cuda_visible_devices.split(",") if device.strip()
        ]
        if not devices or devices == ["-1"]:
            return 0
        return len(devices)

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return 0
    result = subprocess.run(
        [nvidia_smi, "--query-gpu=index", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return len([line for line in result.stdout.splitlines() if line.strip()])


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

    routes = (tmp_path / "0_route5to6.csv").read_text(encoding="utf-8").splitlines()
    assert routes[1].endswith(":[100,101]:200")
    assert routes[2].endswith(":[100,101]:200")

    waiting = people[2]
    assert int(waiting["active"]) == 0
    assert float(waiting["distance"]) == 0.0
    assert float(waiting["last_time_simulated"]) == 0.0


def _signalized_cross_network() -> tuple[
    list[tuple[int, float, float]],
    list[tuple[int, int, int, float, int, float]],
]:
    nodes = [
        (0, -122.401, 37.700),
        (1, -122.400, 37.700),
        (2, -122.399, 37.700),
        (3, -122.400, 37.699),
        (4, -122.400, 37.701),
    ]
    edges = [
        (100, 0, 1, 60.0, 1, 20.0),
        (101, 1, 2, 60.0, 1, 20.0),
        (102, 3, 1, 60.0, 1, 20.0),
        (103, 1, 4, 60.0, 1, 20.0),
    ]
    return nodes, edges


def test_trip_lifecycle_waits_for_departure_then_completes(tmp_path: Path) -> None:
    from frame_format import FrameDecoder

    nodes = [(0, -122.40, 37.70), (1, -122.39, 37.70)]
    edges = [(100, 0, 1, 1200.0, 1, 20.0)]
    departures = (18000.0, 18005.0)
    _write_scenario(
        tmp_path,
        nodes,
        edges,
        [(departure, 0, 1) for departure in departures],
        end_hour=5.05,
        live_viz=True,
        live_viz_interval_s=0.5,
    )

    _run_simulation(tmp_path)

    people = _read_rows(tmp_path / "0_people5to5.csv")
    assert len(people) == 2
    assert [float(person["time_departure"]) for person in people] == list(departures)
    assert all(int(person["active"]) == 2 for person in people)
    assert all(float(person["distance"]) == pytest.approx(1200.0) for person in people)
    assert all(int(person["path_length_gpu"]) == 1 for person in people)

    frames = FrameDecoder().feed((tmp_path / "live_frames.lpf").read_bytes())
    before_second_departure = [
        frame for frame in frames if frame["t"] <= departures[1]
    ]
    shortly_after_second_departure = [
        frame for frame in frames if departures[1] < frame["t"] <= departures[1] + 1.0
    ]
    assert before_second_departure
    assert all(frame["active_agents"] == 1 for frame in before_second_departure)
    assert shortly_after_second_departure
    assert all(frame["active_agents"] == 2 for frame in shortly_after_second_departure)


def test_traffic_signal_waits_on_red_and_proceeds_on_green(tmp_path: Path) -> None:
    from frame_format import FrameDecoder

    nodes, edges = _signalized_cross_network()
    _write_scenario(
        tmp_path,
        nodes,
        edges,
        [(18000.0, 0, 2), (18000.0, 3, 4)],
        end_hour=5.05,
        live_viz=True,
        live_viz_interval_s=0.5,
        node_highway={1: "traffic_signals"},
    )

    _run_simulation(tmp_path)

    people = _read_rows(tmp_path / "0_people5to5.csv")
    assert len(people) == 2
    assert all(int(person["active"]) == 2 for person in people)
    assert all(float(person["distance"]) == pytest.approx(120.0) for person in people)

    red_approach = people[0]
    green_approach = people[1]
    assert float(green_approach["last_time_simulated"]) < 18020.0
    assert float(red_approach["last_time_simulated"]) > 18030.0

    frames = FrameDecoder().feed((tmp_path / "live_frames.lpf").read_bytes())
    red_waiting_frames = [
        frame
        for frame in frames
        if 18010.0 <= frame["t"] <= 18020.0
        and dict(frame["segments"]).get(100) == pytest.approx(0.0, abs=0.01)
    ]
    assert red_waiting_frames
    assert all(
        101 not in dict(frame["segments"])
        for frame in frames
        if frame["t"] <= 18020.0
    )
    assert any(
        101 in dict(frame["segments"]) for frame in frames if frame["t"] > 18020.0
    )
    assert any(
        103 in dict(frame["segments"]) for frame in frames if frame["t"] < 18020.0
    )


def test_stop_sign_delays_vehicle_compared_to_unsignalized_junction(
    tmp_path: Path,
) -> None:
    nodes, edges = _signalized_cross_network()
    free_root = tmp_path / "free"
    stop_root = tmp_path / "stop"
    _write_scenario(
        free_root,
        nodes,
        edges,
        [(18000.0, 0, 2)],
        end_hour=5.05,
    )
    _write_scenario(
        stop_root,
        nodes,
        edges,
        [(18000.0, 0, 2)],
        end_hour=5.05,
        node_highway={1: "stop"},
    )

    _run_simulation(free_root)
    _run_simulation(stop_root)

    free = _read_rows(free_root / "0_people5to5.csv")[0]
    stopped = _read_rows(stop_root / "0_people5to5.csv")[0]
    assert int(free["active"]) == 2
    assert int(stopped["active"]) == 2
    assert float(stopped["last_time_simulated"]) > (
        float(free["last_time_simulated"]) + 1.0
    )


def test_unsignalized_junction_yields_to_higher_priority_road(
    tmp_path: Path,
) -> None:
    nodes, edges = _signalized_cross_network()
    _write_scenario(
        tmp_path,
        nodes,
        edges,
        [(18000.0, 0, 2), (18000.0, 3, 4)],
        end_hour=5.05,
        edge_highway={
            (0, 1): "primary",
            (1, 2): "primary",
            (3, 1): "residential",
            (1, 4): "residential",
        },
    )

    _run_simulation(tmp_path)

    people = _read_rows(tmp_path / "0_people5to5.csv")
    assert len(people) == 2
    assert all(int(person["active"]) == 2 for person in people)
    primary = people[0]
    residential = people[1]
    assert float(primary["last_time_simulated"]) < float(
        residential["last_time_simulated"]
    )


def test_cpu_gpu_parity_stop_and_priority_control(tmp_path: Path) -> None:
    nodes, edges = _signalized_cross_network()
    stop_cpu, stop_gpu, stop_cpu_routes, stop_gpu_routes = _run_cpu_gpu_scenario(
        tmp_path,
        "stop_control",
        nodes,
        edges,
        [(18000.0, 0, 2)],
        node_highway={1: "stop"},
    )
    assert stop_cpu_routes == stop_gpu_routes
    assert len(stop_cpu) == len(stop_gpu) == 1
    for cpu, gpu in zip(stop_cpu, stop_gpu, strict=True):
        assert cpu["p"] == gpu["p"]
        assert int(cpu["active"]) == int(gpu["active"]) == 2
        assert float(cpu["distance"]) == pytest.approx(float(gpu["distance"]), abs=0.01)
    priority_cpu, priority_gpu, priority_cpu_routes, priority_gpu_routes = (
        _run_cpu_gpu_scenario(
            tmp_path,
            "priority_control",
            nodes,
            edges,
            [(18000.0, 0, 2), (18000.0, 3, 4)],
            edge_highway={
                (0, 1): "primary",
                (1, 2): "primary",
                (3, 1): "residential",
                (1, 4): "residential",
            },
        )
    )
    assert priority_cpu_routes == priority_gpu_routes
    assert len(priority_cpu) == len(priority_gpu) == 2
    for cpu, gpu in zip(priority_cpu, priority_gpu, strict=True):
        assert cpu["p"] == gpu["p"]
        assert int(cpu["active"]) == int(gpu["active"]) == 2
        assert float(cpu["distance"]) == pytest.approx(float(gpu["distance"]), abs=0.01)
    assert float(priority_cpu[0]["last_time_simulated"]) < float(
        priority_cpu[1]["last_time_simulated"]
    )
    assert float(priority_gpu[0]["last_time_simulated"]) < float(
        priority_gpu[1]["last_time_simulated"]
    )


@pytest.mark.parametrize("use_cpu", [False, True], ids=["gpu", "cpu"])
def test_dynamic_routing_reroutes_active_vehicle_around_congestion(
    tmp_path: Path, use_cpu: bool
) -> None:
    nodes = [
        (0, -122.400, 37.700),
        (1, -122.399, 37.700),
        (2, -122.398, 37.700),
        (3, -122.399, 37.701),
        (4, -122.398, 37.702),
    ]
    edges = [
        (100, 0, 1, 1000.0, 1, 5.0),
        (110, 1, 2, 100.0, 1, 20.0),
        (111, 2, 4, 100.0, 1, 20.0),
        (120, 1, 3, 105.0, 1, 20.0),
        (121, 3, 4, 105.0, 1, 20.0),
    ]
    trips = [(18000.0, 0, 4)] + [(18000.0, 1, 4) for _ in range(60)]
    _write_scenario(
        tmp_path,
        nodes,
        edges,
        trips,
        end_hour=5.02,
        use_cpu=use_cpu,
        reroute_increment=1,
    )

    output = _run_simulation(tmp_path)

    assert "Rerouted 0/" not in output
    route_lines = (tmp_path / "0_route5to5.csv").read_text(
        encoding="utf-8"
    ).splitlines()
    target_line = next(line for line in route_lines if "[100," in line)
    target_route = target_line.split(":", 1)[1].rsplit(":", 1)[0]
    route_edges = [int(edge) for edge in target_route.strip("[]").split(",")]
    assert 120 in route_edges and 121 in route_edges
    assert 110 not in route_edges and 111 not in route_edges


@pytest.mark.parametrize("use_cpu", [False, True], ids=["gpu", "cpu"])
def test_dynamic_routing_preserves_future_departures_across_batches(
    tmp_path: Path, use_cpu: bool
) -> None:
    nodes = [
        (0, -122.400, 37.700),
        (1, -122.390, 37.700),
    ]
    edges = [(100, 0, 1, 100.0, 1, 30.0)]
    trips = [(18000.0, 0, 1), (18090.0, 0, 1)]
    _write_scenario(
        tmp_path,
        nodes,
        edges,
        trips,
        end_hour=5.05,
        use_cpu=use_cpu,
        reroute_increment=1,
    )

    _run_simulation(tmp_path)

    people = _read_rows(tmp_path / "0_people5to5.csv")
    assert len(people) == 2
    assert all(int(person["active"]) == 2 for person in people)
    assert all(float(person["distance"]) == pytest.approx(100.0) for person in people)


def test_idm_free_flow_accelerates_toward_speed_limit(tmp_path: Path) -> None:
    from frame_format import FrameDecoder

    nodes = [(0, -122.40, 37.70), (1, -122.39, 37.70)]
    edges = [(100, 0, 1, 1000.0, 1, 20.0)]
    speed_limit_mps = 20.0 * 0.44704
    _write_scenario(
        tmp_path,
        nodes,
        edges,
        [(18000.0, 0, 1)],
        end_hour=5.1,
        live_viz=True,
        live_viz_interval_s=0.5,
    )

    _run_simulation(tmp_path)

    people = _read_rows(tmp_path / "0_people5to5.csv")
    assert len(people) == 1
    assert int(people[0]["active"]) == 2
    assert float(people[0]["distance"]) == pytest.approx(1000.0)

    frames = FrameDecoder().feed((tmp_path / "live_frames.lpf").read_bytes())
    edge_speeds = [
        dict(frame["segments"])[100]
        for frame in frames
        if 100 in dict(frame["segments"])
    ]
    assert len(edge_speeds) > 20
    assert edge_speeds[0] < 1.0
    assert max(edge_speeds) == pytest.approx(speed_limit_mps, rel=0.03)
    assert all(speed <= speed_limit_mps + 0.05 for speed in edge_speeds)
    assert all(
        later >= earlier - 0.01
        for earlier, later in zip(edge_speeds, edge_speeds[1:], strict=False)
    )


def test_idm_follower_is_delayed_by_stopped_leader(tmp_path: Path) -> None:
    nodes, edges = _signalized_cross_network()
    solo_root = tmp_path / "solo"
    pair_root = tmp_path / "pair"
    _write_scenario(
        solo_root,
        nodes,
        edges,
        [(18005.0, 0, 2)],
        end_hour=5.05,
        node_highway={1: "traffic_signals"},
    )
    _write_scenario(
        pair_root,
        nodes,
        edges,
        [(18000.0, 0, 2), (18005.0, 0, 2)],
        end_hour=5.05,
        node_highway={1: "traffic_signals"},
    )

    _run_simulation(solo_root)
    _run_simulation(pair_root)

    solo = _read_rows(solo_root / "0_people5to5.csv")[0]
    pair = _read_rows(pair_root / "0_people5to5.csv")
    assert len(pair) == 2
    assert all(int(person["active"]) == 2 for person in pair)

    leader = pair[0]
    follower = pair[1]
    assert float(leader["time_departure"]) == 18000.0
    assert float(follower["time_departure"]) == 18005.0
    assert float(leader["last_time_simulated"]) < float(
        follower["last_time_simulated"]
    )
    assert float(follower["last_time_simulated"]) > float(
        solo["last_time_simulated"]
    )
    assert float(follower["avg_v(mph)"]) < float(solo["avg_v(mph)"])


def test_lane_change_overtakes_only_when_adjacent_lane_is_clear(
    tmp_path: Path,
) -> None:
    nodes = [
        (0, -122.401, 37.700),
        (1, -122.400, 37.700),
        (2, -122.399, 37.700),
        (3, -122.400, 37.699),
        (4, -122.400, 37.701),
    ]
    edges = [
        (100, 0, 1, 120.0, 2, 20.0),
        (101, 1, 2, 60.0, 2, 20.0),
        (102, 3, 1, 60.0, 1, 20.0),
        (103, 1, 4, 60.0, 1, 20.0),
    ]
    clear_root = tmp_path / "clear"
    blocked_root = tmp_path / "blocked"
    _write_scenario(
        clear_root,
        nodes,
        edges,
        [(18000.0, 0, 2), (18006.5, 0, 2)],
        end_hour=5.05,
        node_highway={1: "traffic_signals"},
    )
    _write_scenario(
        blocked_root,
        nodes,
        edges,
        [(18000.0, 0, 2), (18006.0, 0, 2), (18006.5, 0, 2)],
        end_hour=5.05,
        node_highway={1: "traffic_signals"},
    )

    _run_simulation(clear_root)
    _run_simulation(blocked_root)

    clear = _read_rows(clear_root / "0_people5to5.csv")
    assert len(clear) == 2
    assert all(int(person["active"]) == 2 for person in clear)
    assert all(float(person["distance"]) == pytest.approx(180.0) for person in clear)
    clear_leader, clear_follower = clear
    assert float(clear_follower["last_time_simulated"]) < (
        float(clear_leader["last_time_simulated"]) - 2.0
    )

    blocked = _read_rows(blocked_root / "0_people5to5.csv")
    assert len(blocked) == 3
    assert all(int(person["active"]) == 2 for person in blocked)
    assert all(
        float(person["distance"]) == pytest.approx(180.0) for person in blocked
    )
    blocked_leader = blocked[0]
    blocked_follower = blocked[2]
    assert float(blocked_follower["time_departure"]) == 18006.5
    assert float(blocked_follower["last_time_simulated"]) > (
        float(blocked_leader["last_time_simulated"]) + 1.0
    )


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
    assert all("active_agents" in frame for frame in frames)
    assert any(frame["active_agents"] > 0 for frame in frames)
    assert [frame["t"] for frame in frames] == sorted(frame["t"] for frame in frames)
    occupied_ids = {
        edge_id for frame in frames for edge_id, _ in frame.get("segments", [])
    }
    assert occupied_ids
    assert occupied_ids <= {edge[0] for edge in edges}


def _run_cpu_gpu_scenario(
    tmp_path: Path,
    name: str,
    nodes: list[tuple[int, float, float]],
    edges: list[tuple[int, int, int, float, int, float]],
    trips: list[tuple[float, int, int]],
    *,
    end_hour: float = 5.05,
    node_highway: dict[int, str] | None = None,
    edge_highway: dict[tuple[int, int], str] | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[str], list[str]]:
    cpu_root = tmp_path / f"{name}_cpu"
    gpu_root = tmp_path / f"{name}_gpu"
    _write_scenario(
        cpu_root,
        nodes,
        edges,
        trips,
        end_hour=end_hour,
        use_cpu=True,
        node_highway=node_highway,
        edge_highway=edge_highway,
    )
    _write_scenario(
        gpu_root,
        nodes,
        edges,
        trips,
        end_hour=end_hour,
        node_highway=node_highway,
        edge_highway=edge_highway,
    )
    _run_simulation(cpu_root)
    _run_simulation(gpu_root)
    cpu_people = _read_rows(cpu_root / "0_people5to5.csv")
    gpu_people = _read_rows(gpu_root / "0_people5to5.csv")
    cpu_routes = (
        (cpu_root / "0_route5to5.csv").read_text(encoding="utf-8").splitlines()
    )
    gpu_routes = (
        (gpu_root / "0_route5to5.csv").read_text(encoding="utf-8").splitlines()
    )
    return cpu_people, gpu_people, cpu_routes, gpu_routes


def _assert_cpu_gpu_people_parity(
    cpu_people: list[dict[str, str]],
    gpu_people: list[dict[str, str]],
    cpu_routes: list[str],
    gpu_routes: list[str],
) -> None:
    assert len(cpu_people) == len(gpu_people)
    assert cpu_routes == gpu_routes
    for cpu, gpu in zip(cpu_people, gpu_people, strict=True):
        for field in ("p", "init_intersection", "end_intersection"):
            assert cpu[field] == gpu[field]
        assert float(cpu["time_departure"]) == pytest.approx(
            float(gpu["time_departure"]), abs=1e-3
        )
        assert float(cpu["distance"]) == pytest.approx(float(gpu["distance"]), abs=1e-3)
        assert int(cpu["active"]) == int(gpu["active"])
        assert int(cpu["path_length_cpu"]) == int(gpu["path_length_cpu"])
        assert int(cpu["path_length_gpu"]) == int(gpu["path_length_gpu"])
        assert float(cpu["last_time_simulated"]) == pytest.approx(
            float(gpu["last_time_simulated"]), abs=2.5
        )
        assert float(cpu["avg_v(mph)"]) == pytest.approx(
            float(gpu["avg_v(mph)"]), abs=2.0
        )


def test_cpu_gpu_parity_trip_lifecycle(tmp_path: Path) -> None:
    nodes = [(0, -122.40, 37.70), (1, -122.39, 37.70)]
    edges = [(100, 0, 1, 1200.0, 1, 20.0)]
    departures = [18000.0, 18005.0]
    cpu, gpu, cpu_routes, gpu_routes = _run_cpu_gpu_scenario(
        tmp_path,
        "lifecycle",
        nodes,
        edges,
        [(departure, 0, 1) for departure in departures],
    )

    _assert_cpu_gpu_people_parity(cpu, gpu, cpu_routes, gpu_routes)
    for people in (cpu, gpu):
        assert all(int(person["active"]) == 2 for person in people)
        assert [float(person["time_departure"]) for person in people] == departures
        assert float(people[1]["last_time_simulated"]) > (
            float(people[0]["last_time_simulated"]) + 4.0
        )


def test_cpu_gpu_parity_idm_free_flow_and_following(tmp_path: Path) -> None:
    nodes = [(0, -122.40, 37.70), (1, -122.39, 37.70)]
    edges = [(100, 0, 1, 1000.0, 1, 20.0)]
    free_cpu, free_gpu, free_cpu_routes, free_gpu_routes = _run_cpu_gpu_scenario(
        tmp_path,
        "free_flow",
        nodes,
        edges,
        [(18000.0, 0, 1)],
    )
    _assert_cpu_gpu_people_parity(
        free_cpu, free_gpu, free_cpu_routes, free_gpu_routes
    )
    for people in (free_cpu, free_gpu):
        assert len(people) == 1
        assert int(people[0]["active"]) == 2
        assert float(people[0]["distance"]) == pytest.approx(1000.0)

    signal_nodes, signal_edges = _signalized_cross_network()
    pair_cpu, pair_gpu, pair_cpu_routes, pair_gpu_routes = _run_cpu_gpu_scenario(
        tmp_path,
        "following",
        signal_nodes,
        signal_edges,
        [(18000.0, 0, 2), (18005.0, 0, 2)],
        node_highway={1: "traffic_signals"},
    )
    _assert_cpu_gpu_people_parity(pair_cpu, pair_gpu, pair_cpu_routes, pair_gpu_routes)
    for people in (pair_cpu, pair_gpu):
        assert len(people) == 2
        assert all(int(person["active"]) == 2 for person in people)
        assert float(people[1]["last_time_simulated"]) >= float(
            people[0]["last_time_simulated"]
        )


def test_cpu_gpu_parity_traffic_signal_wait_and_proceed(tmp_path: Path) -> None:
    nodes, edges = _signalized_cross_network()
    cpu, gpu, cpu_routes, gpu_routes = _run_cpu_gpu_scenario(
        tmp_path,
        "signal",
        nodes,
        edges,
        [(18000.0, 0, 2), (18000.0, 3, 4)],
        node_highway={1: "traffic_signals"},
    )
    _assert_cpu_gpu_people_parity(cpu, gpu, cpu_routes, gpu_routes)
    for people in (cpu, gpu):
        assert all(int(person["active"]) == 2 for person in people)
        red_approach = people[0]
        green_approach = people[1]
        assert float(green_approach["last_time_simulated"]) < 18020.0
        assert float(red_approach["last_time_simulated"]) > (
            float(green_approach["last_time_simulated"]) + 10.0
        )


def test_cpu_gpu_parity_lane_change_clear_and_blocked(tmp_path: Path) -> None:
    nodes = [
        (0, -122.401, 37.700),
        (1, -122.400, 37.700),
        (2, -122.399, 37.700),
        (3, -122.400, 37.699),
        (4, -122.400, 37.701),
    ]
    edges = [
        (100, 0, 1, 120.0, 2, 20.0),
        (101, 1, 2, 60.0, 2, 20.0),
        (102, 3, 1, 60.0, 1, 20.0),
        (103, 1, 4, 60.0, 1, 20.0),
    ]
    clear_cpu, clear_gpu, clear_cpu_routes, clear_gpu_routes = (
        _run_cpu_gpu_scenario(
            tmp_path,
            "lane_clear",
            nodes,
            edges,
            [(18000.0, 0, 2), (18006.5, 0, 2)],
            node_highway={1: "traffic_signals"},
        )
    )
    _assert_cpu_gpu_people_parity(
        clear_cpu, clear_gpu, clear_cpu_routes, clear_gpu_routes
    )
    for people in (clear_cpu, clear_gpu):
        assert all(int(person["active"]) == 2 for person in people)
        assert float(people[1]["last_time_simulated"]) < float(
            people[0]["last_time_simulated"]
        )

    blocked_cpu, blocked_gpu, blocked_cpu_routes, blocked_gpu_routes = (
        _run_cpu_gpu_scenario(
            tmp_path,
            "lane_blocked",
            nodes,
            edges,
            [(18000.0, 0, 2), (18006.0, 0, 2), (18006.5, 0, 2)],
            node_highway={1: "traffic_signals"},
        )
    )
    _assert_cpu_gpu_people_parity(
        blocked_cpu, blocked_gpu, blocked_cpu_routes, blocked_gpu_routes
    )
    for people in (blocked_cpu, blocked_gpu):
        assert all(int(person["active"]) == 2 for person in people)
        assert float(people[2]["last_time_simulated"]) > (
            float(people[0]["last_time_simulated"]) + 1.0
        )
        assert float(people[2]["last_time_simulated"]) > float(
            people[1]["last_time_simulated"]
        )


def test_two_gpu_partition_preserves_single_gpu_trip_outcomes(tmp_path: Path) -> None:
    """Check the paper's GPU-count consistency claim across a ghost-zone edge."""
    if _visible_gpu_count() < 2:
        pytest.skip("the cross-GPU consistency check requires two visible GPUs")

    nodes = [
        (0, -122.40, 37.70),
        (1, -122.39, 37.70),
        (2, -122.38, 37.70),
        (3, -122.37, 37.70),
    ]
    edges = [
        (100, 0, 1, 100.0, 1, 30.0),
        (101, 1, 2, 100.0, 1, 30.0),
        (102, 2, 3, 100.0, 1, 30.0),
    ]
    trips = [(18000.0, 0, 3), (18005.0, 0, 3)]
    single_root = tmp_path / "single_gpu"
    multi_root = tmp_path / "two_gpus"
    _write_scenario(single_root, nodes, edges, trips)
    _write_scenario(
        multi_root,
        nodes,
        edges,
        trips,
        num_gpus=2,
        partitions=[0, 0, 1, 1],
    )

    _run_simulation(single_root)
    _run_simulation(multi_root)

    single_people = _read_rows(single_root / "0_people5to6.csv")
    multi_people = _read_rows(multi_root / "0_people5to6.csv")
    assert len(single_people) == len(multi_people) == len(trips)
    for single, multi in zip(single_people, multi_people, strict=True):
        assert single["p"] == multi["p"]
        assert int(single["active"]) == int(multi["active"]) == 2
        assert int(single["path_length_cpu"]) == int(multi["path_length_cpu"]) == 3
        assert float(single["distance"]) == pytest.approx(300.0)
        assert float(multi["distance"]) == pytest.approx(300.0)

    single_routes = (
        (single_root / "0_route5to6.csv").read_text(encoding="utf-8").splitlines()
    )
    multi_routes = (
        (multi_root / "0_route5to6.csv").read_text(encoding="utf-8").splitlines()
    )
    assert single_routes == multi_routes
