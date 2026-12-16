#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON_BIN=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
RUN_DIR=${GEOBRIDGE_RUN_DIR:-"$PROJECT_DIR/runs/geobridge_ts/joint_8k_2b_compare_20261215"}
exec "$PYTHON_BIN" "$PROJECT_DIR/scripts/status_8k_2b_comparison.py" "$RUN_DIR"
