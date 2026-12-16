#!/usr/bin/env bash
set -euo pipefail

python3 -m pytest tests/ -q

if [[ -x build/test_live_viz ]]; then
  ctest --test-dir build -R live_viz_format --output-on-failure
fi
