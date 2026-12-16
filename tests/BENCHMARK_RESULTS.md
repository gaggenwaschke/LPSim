# LPSim benchmark results

This is an opt-in measurement log, not a pass/fail test. The benchmark script
uses the bundled SF Bay Area network and its 5,000-trip demand file. It runs
static SP routing with one GPU, a 0.5-second timestep, a 5:00–12:00 simulation
window, and live visualization disabled. Route-cache files are removed before
each run so every run uses the same fresh-cache setup.

Run three fresh-cache measurements with a local binary:

```bash
LPSIM_SIMULATOR_BIN=build/lpsim tests/bench_baseline.sh --runs 3
```

Or run against a GPU-enabled Docker image:

```bash
LPSIM_DOCKER_IMAGE=lpsim tests/bench_baseline.sh --runs 3
```

The script prints both the simulator-reported GPU simulation time and the
end-to-end wall time, along with the source commit, host, GPU/driver, CUDA build
metadata, and selected backend. It uses a temporary copy of the input network,
so benchmark outputs and route caches do not modify the repository data.
The printed commit describes the current source checkout; for a prebuilt image,
record the commit used to build that image as well.

Record one row per run. Keep compiler flags, image tag, GPU power/clock policy,
and any other relevant setup in the notes so results can be compared later.

| Date (UTC) | LPSim commit | Backend / build flags | GPU / driver | CUDA / compiler | Run | Simulation time (ms) | End-to-end time (s) | Notes |
|---|---|---|---|---|---:|---:|---:|---|
| 2026-12-16 | cba537d-dirty | `lpsim:correctness`; `75-real;75-virtual`, `-O3 -w -march=native` | RTX 2070 / 620.73.04 | CUDA 13.5.79 / GNU 15.2 | 1 | 9487 | 18.573 | 5,000 trips; one-run smoke measurement |
| YYYY-MM-DD |  |  |  |  | 1 |  |  |  |
