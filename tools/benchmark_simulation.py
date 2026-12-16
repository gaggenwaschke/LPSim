"""Run an opt-in, repeatable GPU benchmark on the bundled 5,000-trip dataset."""

from __future__ import annotations

import argparse
import csv
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NETWORK = REPOSITORY_ROOT / "data" / "networks" / "sf_bay_area"
SIMULATION_TIME = re.compile(r"Simulation time = (\d+) ms")
CUDA_BUILD = re.compile(r"\[LPSim CUDA\] nvcc=([^ ]+) architectures=([^\r\n]+)")
CUDA_DEVICE = re.compile(r'\[LPSim CUDA\] device=0 name="([^"]+)" cc=([^ ]+)')


def _simulator_command(
    args: argparse.Namespace, workspace: Path
) -> tuple[list[str], str]:
    binary = args.binary or os.environ.get("LPSIM_SIMULATOR_BIN")
    image = args.docker_image or os.environ.get("LPSIM_DOCKER_IMAGE")
    if binary and image:
        raise SystemExit(
            "Choose either --binary/LPSIM_SIMULATOR_BIN or --docker-image/LPSIM_DOCKER_IMAGE"
        )
    if binary:
        binary_path = Path(binary).expanduser().resolve()
        if not binary_path.is_file():
            raise SystemExit(f"Simulator binary not found: {binary_path}")
        return [str(binary_path)], f"binary: {binary_path}"
    if image:
        docker = shutil.which("docker")
        if docker is None:
            raise SystemExit("docker is required when a Docker image is selected")
        command = [
            docker,
            "run",
            "--rm",
            "--gpus",
            "all",
            "-v",
            f"{workspace.resolve()}:/work",
            "-w",
            "/work",
            image,
            "/lpsim/build/lpsim",
        ]
        return command, f"Docker image: {image}"

    local_binary = REPOSITORY_ROOT / "build" / "lpsim"
    if local_binary.is_file():
        return [str(local_binary)], f"binary: {local_binary}"
    raise SystemExit(
        "Set LPSIM_SIMULATOR_BIN or LPSIM_DOCKER_IMAGE, or build build/lpsim first"
    )


def _write_config(path: Path) -> None:
    options = [
        "[General]",
        "GUI=false",
        "USE_CPU=false",
        "NETWORK_PATH=data/networks/benchmark/",
        "USE_JOHNSON_ROUTING=false",
        "USE_SP_ROUTING=true",
        "USE_PREV_PATHS=false",
        "LIMIT_NUM_PEOPLE=-1",
        "ADD_RANDOM_PEOPLE=false",
        "NUM_PASSES=1",
        "TIME_STEP=0.5",
        "START_HR=5",
        "END_HR=12",
        "OD_DEMAND_FILENAME=od_demand.csv",
        "SHOW_BENCHMARKS=false",
        "REROUTE_INCREMENT=0",
        "NUM_GPUS=1",
        "LIVE_VIZ=false",
        "RUN_UNIT_TESTS=false",
    ]
    path.write_text("\n".join(options) + "\n", encoding="utf-8")


def _trip_count(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as stream:
        return sum(1 for _ in csv.DictReader(stream))


def _git_version() -> str:
    result = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    version = result.stdout.strip() if result.returncode == 0 else "unknown"
    dirty = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    return f"{version}{'-dirty' if dirty.stdout.strip() else ''}"


def _gpu_setup() -> str:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return "unavailable (record GPU and driver manually)"
    result = subprocess.run(
        [
            nvidia_smi,
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=int, default=3, help="number of fresh-cache runs (default: 3)"
    )
    parser.add_argument(
        "--network",
        type=Path,
        default=DEFAULT_NETWORK,
        help="network directory containing nodes.csv, edges.csv, and od_demand.csv",
    )
    parser.add_argument(
        "--binary", help="simulator executable; defaults to LPSIM_SIMULATOR_BIN"
    )
    parser.add_argument(
        "--docker-image", help="runtime image; defaults to LPSIM_DOCKER_IMAGE"
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    source_network = args.network.expanduser()
    if not source_network.is_absolute():
        source_network = (REPOSITORY_ROOT / source_network).resolve()
    required = ("nodes.csv", "edges.csv", "od_demand.csv")
    missing = [name for name in required if not (source_network / name).is_file()]
    if missing:
        raise SystemExit(
            f"Missing benchmark network files in {source_network}: {', '.join(missing)}"
        )

    with tempfile.TemporaryDirectory(prefix="lpsim-benchmark-") as temp_dir:
        workspace = Path(temp_dir)
        network = workspace / "data" / "networks" / "benchmark"
        network.mkdir(parents=True)
        for name in required:
            source = source_network / name
            if source.is_file():
                shutil.copy2(source, network / name)
        _write_config(workspace / "data" / "command_line_options.ini")
        command, backend = _simulator_command(args, workspace)

        print(f"Source checkout commit: {_git_version()}")
        print(f"Backend: {backend}")
        print(f"Host: {platform.platform()}")
        print(f"GPU/driver: {_gpu_setup()}")
        print(f"Network: {source_network}")
        print(f"Demand trips: {_trip_count(network / 'od_demand.csv')}")
        print(
            "Configuration: SP routing, static routes, 1 GPU, 5:00-12:00, "
            "0.5 s timestep, live viz off"
        )

        wall_times: list[float] = []
        simulation_times_ms: list[int] = []
        for run_number in range(1, args.runs + 1):
            for cache_file in network.glob("route_cache_*.bin"):
                cache_file.unlink()
            started = time.perf_counter()
            result = subprocess.run(
                command,
                cwd=workspace,
                capture_output=True,
                text=True,
                check=False,
            )
            wall_time = time.perf_counter() - started
            output = result.stdout + result.stderr
            if result.returncode != 0 or "Simulation Ended" not in output:
                sys.stderr.write(output)
                raise SystemExit(
                    f"Benchmark run {run_number} failed (exit {result.returncode})"
                )
            match = SIMULATION_TIME.search(output)
            if match is None:
                sys.stderr.write(output)
                raise SystemExit(f"Run {run_number} did not report simulator time")

            simulation_time_ms = int(match.group(1))
            wall_times.append(wall_time)
            simulation_times_ms.append(simulation_time_ms)
            print(
                f"Run {run_number}/{args.runs}: simulator={simulation_time_ms} ms, "
                f"end-to-end={wall_time:.3f} s"
            )
            for pattern in (CUDA_BUILD, CUDA_DEVICE):
                setup_match = pattern.search(output)
                if setup_match:
                    print(f"  {setup_match.group(0)}")

        print(
            f"Median of {args.runs} runs: simulator="
            f"{statistics.median(simulation_times_ms):g} ms, end-to-end="
            f"{statistics.median(wall_times):.3f} s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
