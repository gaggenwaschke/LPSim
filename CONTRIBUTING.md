# Contributing to LPSim

LPSim welcomes contributions in GPU optimization, traffic modeling, RL integration, and multi-modal simulation.

## Quick Start

Requirements: Docker with the NVIDIA Container Toolkit and an NVIDIA driver that
supports the CUDA 13.x runtime (driver 580 or newer).

```bash
git clone git@github.com:Xuan-1998/LPSim.git && cd LPSim
docker build -t lpsim .
docker run --gpus all --rm lpsim ./build/lpsim
```

The Dockerfile is a multi-stage Ubuntu 26.04 / CUDA 13.5.1 / Qt6 image that
builds Boost and Pandana (libchrouting) from source. The build also compiles and
runs `test_live_viz`.

For Python tools and tests (Python 3.10 or newer), install `uv` and sync the
development environment on the host:

```bash
uv sync --locked --extra dev --extra tools
uv run --locked pytest tests/ -q
uv run --locked ruff check tests tools/benchmark_simulation.py
uv run --locked black --check tests tools/benchmark_simulation.py
```

## Development Workflow

1. Create a feature branch from `multi-gpu-multimode`
2. Make changes and update the relevant docs (`README.md`, `CONTRIBUTING.md`,
   `docs/gpu-builds.md`)
3. Verify the build passes with `docker build -t lpsim .`
4. Run the Python test suite and linters on the host
5. Test GPU simulation changes with the bundled `sf_bay_area` network
6. Push and create a PR against `multi-gpu-multimode`
7. CI builds the tracked Docker image and runs uv-managed pytest/tool smoke checks

## Code Style

- C++/CUDA: use existing formatting (spaces, braces on same line)
- CUDA kernels: prefer `__restrict__` on pointer params, use `gpuErrchk()` macro
- Python tools: PEP 8, type hints where helpful (`ruff` and `black` enforced)

## Areas for Contribution

- **Multi-GPU optimization**: stream pipelining, dynamic repartitioning, NCCL integration
- **Traffic modeling**: new vehicle types, intersection logic, signal control
- **RL/AI integration**: per-timestep state export, Gymnasium env improvements
- **Live visualization**: additional layers, metrics, and frame stream tooling
- **Profiling**: roofline analysis, memory bandwidth optimization

## Testing

GPU simulation requires NVIDIA GPU hardware. CI builds the Docker image on
CPU-only runners and runs the Python tests on the host.

```bash
# Host test suite (GPU integration cases skip unless a simulator is configured)
uv run --locked --extra dev pytest tests/ -q

# C++ live-viz encoder test: built and run by docker build, or locally via CMake
ctest --test-dir build -R live_viz_format
# or: ./build/test_live_viz

# GPU simulation correctness tests with a built runtime image and an available GPU
LPSIM_DOCKER_IMAGE=lpsim uv run --locked --extra dev pytest tests/test_simulation_correctness.py -q
# Or use a locally built simulator binary
LPSIM_SIMULATOR_BIN=build/lpsim uv run --locked --extra dev pytest tests/test_simulation_correctness.py -q

# Opt-in benchmark (timings are recorded manually; they are not test thresholds)
LPSIM_DOCKER_IMAGE=lpsim uv run --locked lpsim-benchmark --runs 3

# Generate test demand
uv run --locked python tools/generate_demand.py --network data/networks/sf_bay_area --num-trips 1000

# Run simulation (requires GPU)
docker run --gpus all --rm lpsim ./build/lpsim
```

The simulation correctness cases use small generated networks and check route
selection, trip completion, departure/end-time boundaries, empty demand, and
live-visualization segment IDs. When two GPUs are visible, an additional case
compares trip outcomes across a partition boundary with single-GPU results.
They check functional outputs only. Set either `LPSIM_DOCKER_IMAGE` or
`LPSIM_SIMULATOR_BIN` to enable them; otherwise they are skipped so host-only
test runs do not require a GPU.
The opt-in benchmark and its results log are documented in
`tests/BENCHMARK_RESULTS.md`; after `uv sync --locked`, run it with
`uv run --locked lpsim-benchmark --runs 3`.

To try the live visualizer, enable `LIVE_VIZ=true` in
`data/command_line_options.ini` (SP routing only) and follow the instructions in
`README.md`.

## Reporting Issues

Include: GPU model, CUDA version, Docker image version, and the full error output.
