#!/usr/bin/env bash
set -euo pipefail

uv run --locked --extra dev pytest tests/ -q

if [[ -x build/test_live_viz ]]; then
  ctest --test-dir build -R live_viz_format --output-on-failure
fi
