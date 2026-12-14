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

For Python tools and tests (Python 3.10 or newer), install development
dependencies on the host:

```bash
python3 -m pip install -e ".[dev,tools]"
python3 -m pytest tests/ -q
ruff check . && black --check .
```

## Development Workflow

1. Create a feature branch from `multi-gpu-multimode`
2. Make changes and update the relevant docs (`README.md`, `CONTRIBUTING.md`,
   `docs/gpu-builds.md`)
3. Verify the build passes with `docker build -t lpsim .`
4. Run the Python test suite and linters on the host
5. Test GPU simulation changes with the bundled `sf_bay_area` network
6. Push and create a PR against `multi-gpu-multimode`
7. CI builds the tracked Docker image and runs pytest/tool smoke checks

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
# Python test suite (includes live-viz wire format decoder tests)
python3 -m pytest tests/ -q

# C++ live-viz encoder test: built and run by docker build, or locally via CMake
ctest --test-dir build -R live_viz_format
# or: ./build/test_live_viz

# Generate test demand
python3 tools/generate_demand.py --network data/networks/sf_bay_area --num-trips 1000

# Run simulation (requires GPU)
docker run --gpus all --rm lpsim ./build/lpsim
```

To try the live visualizer, enable `LIVE_VIZ=true` in
`data/command_line_options.ini` (SP routing only) and follow the instructions in
`README.md`.

## Reporting Issues

Include: GPU model, CUDA version, Docker image version, and the full error output.
