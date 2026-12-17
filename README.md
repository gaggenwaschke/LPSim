# LPSim: Large-scale Parallel Simulator

GPU-accelerated, multi-GPU simulator for large-scale network flow and agent-based optimization: powers ICML 2026 deep-RL ride-hailing dispatch, MoE routing policies, and closed-loop LLM-driven fleet optimization.

<img width="1200" alt="LPSim Bay Area" src="https://github.com/Xuan-1998/LPSim/assets/58761221/1c41f659-aee0-4887-99e0-39b0133154ce">

---

## Key Features

| Feature | Description |
|---------|-------------|
| **Multi-GPU** | Graph-partitioned simulation across 1-8 GPUs with ghost-zone vehicle migration |
| **Large-scale** | 223K+ nodes, 540K+ edges in seconds on a single GPU |
| **Multi-modal** | Cars + UAM (urban air mobility) with vertiport queueing |
| **RL-ready** | Gymnasium environment wrapper for training dispatch/pricing policies |
| **LLM-ready** | Structured state API compatible with OpenAI/Anthropic tool-use |
| **Web Viz** | Browser-based 3D network visualization and live simulation streaming via deck.gl |

---

## Quick Start

Requires Docker with the NVIDIA Container Toolkit and an NVIDIA driver that
supports the CUDA 13.x runtime (driver 580 or newer).

```bash
# Clone and build the self-contained GPU image
git clone https://github.com/Xuan-1998/LPSim.git && cd LPSim
docker build -t lpsim .

# Run the default simulation
docker run --gpus all --rm lpsim ./build/lpsim
```

The multi-stage Dockerfile is based on Ubuntu 26.04 with CUDA 13.5.1, Qt6,
and Boost/Pandana built from source. Override `LPSIM_CUDA_ARCHITECTURES` to
target specific GPUs (for example `"90-real;90-virtual"`), and use
`LPSIM_ARCH_FLAGS` / `LPSIM_CXXFLAGS` for host tuning. The image build also
compiles and runs the host-only C++ wire-format tests.

### GPU architecture compatibility

Without an explicit architecture option, LPSim builds a portable CUDA binary.
CUDA 12.8+ includes native code for A100, L40/L40S, H100/H200, and B100/B200,
plus PTX fallbacks. Older toolkits retain PTX so Blackwell GPUs can use driver
JIT compilation. A machine-specific build can still use, for example,
`-DCMAKE_CUDA_ARCHITECTURES="90-real;90-virtual"`.

See [Portable NVIDIA GPU builds](docs/gpu-builds.md) for architecture profiles,
artifact inspection, and native/JIT validation commands.

## Web Visualizer

### Static network view

```bash
uv run --locked python viz/server.py --network data/networks/sf_bay_area
# Open http://localhost:8080
```

### Live simulation view

Enable the structured binary frame dump (`.lpf`, magic `LPSV`) in
`data/command_line_options.ini`:

```ini
LIVE_VIZ=true
LIVE_VIZ_FILE=viz_out/live_frames.lpf
LIVE_VIZ_INTERVAL_S=10
LIVE_VIZ_MAX_FPS=30
```

`LIVE_VIZ_INTERVAL_S` controls simulated-time sampling. `LIVE_VIZ_MAX_FPS`
caps frame export by wall-clock rate (`0` = unlimited) so dense sampling does
not inflate simulation overhead. Live export requires GPU simulation with SP
routing (`USE_SP_ROUTING=true`).
When running in Docker, mount the output directory:

```bash
mkdir -p viz_out
docker run --gpus all --rm -v "$PWD/viz_out":/lpsim/viz_out lpsim ./build/lpsim
```

Then start the live bridge on the host (the runtime image has no Python) and
open the live page:

```bash
uv run --locked python viz/live_server.py \
    --frames viz_out/live_frames.lpf \
    --network data/networks/sf_bay_area \
    --port 8080 --max-fps 30
# Open http://localhost:8080
```

`viz/live_server.py` tails the frame file while the simulation runs and streams
raw binary `.lpf` frames over HTTP to the deck.gl/MapLibre page in
`viz/live.html`; the browser parses the frames directly without a JSON
round-trip. The page colors road segments by the average vehicle speed as a
share of each street's speed limit (keyed by `edges.csv` `uniqueid`); segments
with no active vehicles are omitted from each frame and stay at the free-flow
green color. `--max-fps` caps stream
updates (`0` = unlimited); the page coalesces incoming frames and caps deck.gl
rendering at 30 FPS by default. Override the browser cap with `?maxFps=15` (or
`?maxFps=0` for unlimited). The panel also shows active agents, occupied
segments, an exponential moving average of simulation speed relative to
real time, and the simulation timestep. The version 4 frame format is
documented in `viz/frame_format.py`.

## Development and Tests

Python 3.10 or newer and `uv` are required for the tools, RL environment, and
tests. See the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync --locked --extra dev --extra tools
uv run --locked pytest tests/ -q
uv run --locked ruff check tests tools/benchmark_simulation.py
uv run --locked black --check tests tools/benchmark_simulation.py
```

For C++ tests, build inside the CUDA development image (or a native toolchain
matching the Dockerfile) and run `ctest --test-dir build -R live_viz_format`
or `./build/test_live_viz`.

For an opt-in GPU benchmark and a contributor log for recording version/setup
and measured times, see [`tests/BENCHMARK_RESULTS.md`](tests/BENCHMARK_RESULTS.md).

## Performance Notes

Static CH routing results are cached under the active network directory as
`route_cache_<hash>.bin`. The hash covers the OD pairs, departure times,
simulation window, reroute interval, and network files, so changing demand or
network data automatically invalidates the cache. Delete the cache files to
force a recompute. When running in Docker, mount the network directory if you
want the cache to persist between containers; if the directory is read-only the
cache is simply skipped.

`REROUTE_INCREMENT` sets the congestion-update interval in minutes (default
`5`, i.e. 300 simulated seconds; set `0` for static free-flow routing). When
enabled, observed edge travel speeds update routing impedances at each batch
boundary and active vehicles are rerouted from their current edge to their
destination. Dynamic multi-batch runs are not route-cached.

Traffic signals only change every 20 simulated seconds. For networks without
UAM/vertiport edges, LPSim skips the intersection-update kernel between signal
events.

Per-GPU vehicle state is stored as a structure of arrays (`VehicleSoA`): each
hot simulation field occupies its own contiguous device array, while
`B18TrafficVehicle` remains the host/migration record layout. This avoids
loading the full vehicle struct for every lane, speed, and position access. In
a 500,000-vehicle SF Bay Area run (08:00–15:00, live segmentation enabled), the
microsimulation phase dropped from about 103 s to about 43 s on an RTX 2070.

## Generate a Custom OpenStreetMap Network

With Python 3.10 or newer, install `uv` and the optional network-generation
dependencies, then export a place directly to LPSim's current CSV schema:

```bash
uv sync --locked --extra network
uv run --locked --extra network lpsim-network \
    --place "Berkeley, California, USA" \
    --output data/networks/berkeley
```

For reproducible or offline conversion, pass an existing OSMnx GraphML file:

```bash
uv run --locked --extra network lpsim-network \
    --graphml berkeley.graphml \
    --output data/networks/berkeley
```

The exporter keeps the largest strongly connected component by default,
normalizes missing lane/speed attributes, reduces parallel OSM edges to the
fastest free-flow edge, and writes dense sequential node/edge identifiers.
When the source contains curved-edge geometry, the exporter also writes
optional intermediate shape points to `edge_geometry.csv`; the static and live
visualizers use those polylines when present and otherwise fall back to straight
endpoint segments. Generate demand and optional GPU partitions with the existing
tools below.

## Generate Synthetic Demand

```bash
uv run --locked python tools/generate_demand.py \
    --network data/networks/sf_bay_area \
    --num-trips 10000 --model poisson --seed 42
```

---

## Project Structure

```
src/
  simulator/     CUDA kernels + multi-GPU orchestration
  routing/       Contraction hierarchies shortest path
  io/            Network and demand CSV loaders
include/lpsim/  Public headers (vehicle, edge, intersection structs)
data/           Network data + configuration
tools/          Python utilities (demand gen, partitioner, profiler)
lpsim_env/      RL (Gymnasium) + LLM playground interfaces
viz/            Web-based traffic visualizer
tests/          Unit tests
```

---

## Performance

| Scale | Vehicles | GPU Sim Time | Total Steps |
|-------|----------|-------------|-------------|
| Small | 5,000 | 15.5s | — |
| Large | 500,000 | 24.3s | 5.29 billion |

Sub-linear scaling: 100x more vehicles → only 1.57x more GPU time.

| Metric | Value |
|--------|-------|
| Network | SF Bay Area: 223K nodes, 540K edges |
| Routing | 500K paths via CH in 2.4s (192 threads) |
| GPU Memory | ~2.4 GB for full network |

## Live Demo

[**Open the interactive network visualizer →**](https://xuan-1998.github.io/LPSim/)

---

## LLM Integration

```python
from lpsim_env.llm_interface import LPSimPlayground, TOOL_DEFINITION

playground = LPSimPlayground(network="sf_bay_area", num_trips=5000)
state = playground.get_state()
print(state.to_prompt_context())  # Natural language for LLM context

# Use TOOL_DEFINITION with OpenAI/Anthropic function calling
```

## RL Environment

```python
from lpsim_env import LPSimEnv

env = LPSimEnv(network_path="data/networks/sf_bay_area", reward_type="travel_time")
obs, info = env.reset()
obs, reward, done, trunc, info = env.step(action)
```

---

## Citing LPSim

If LPSim contributes to your work, please cite the relevant paper(s):

**Multi-GPU Traffic Simulation (Transportation Research Part C, 2024)**
> Jiang, X., Sengupta, R., Demmel, J., & Williams, S. (2024). *Large scale multi-GPU based parallel traffic simulation for accelerated traffic assignment and propagation.* Transportation Research Part C: Emerging Technologies, 169, 104873. [link](https://www.sciencedirect.com/science/article/pii/S0968090X24003942)

**Deep RL for Ride-Hailing Dispatch (ICML 2026)**
> Tang, Y., Cui, K., Park, J. H., Zhao, Y., Jiang, X.†, He, H., Zhuang, D., Wang, S., Yu, J., Koutsopoulos, H., & Zhao, J. (2026). *RAST-MoE-RL: A Regime-Aware Spatio-Temporal MoE Framework for Deep Reinforcement Learning in Ride-Hailing.* International Conference on Machine Learning (ICML). [arXiv:2512.13727](https://arxiv.org/abs/2512.13727)
>
> † Corresponding author

**Urban Air Mobility Integration (Journal of Air Transportation, 2023)**
> Jiang, X., Tang, Y., Cao, J., Bulusu, V., Yang, H., Peng, X., Zheng, Y., Zhao, J., & Sengupta, R. (2023). *Simulating Integration of Urban Air Mobility into Existing Transportation Systems: Survey.* Journal of Air Transportation, 32(3), 97-107. [link](https://arc.aiaa.org/doi/10.2514/1.D0431)

**Time-Driven Simulation Framework (ACM SIGSIM, 2024)**
> Jiang, X. (2024). *Designing a Time-Driven Simulation Framework for Large-Scale Networks.* Proceedings of the 38th ACM SIGSIM Conference on Principles of Advanced Discrete Simulation (PADS).

---

## License

MIT
