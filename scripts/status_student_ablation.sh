#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON_BIN=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
RUN_DIR=${1:-${GEOBRIDGE_RUN_DIR:-"$PROJECT_DIR/runs/geobridge_ts/student_ablation_8k_20261215"}}
exec "$PYTHON_BIN" -B "$PROJECT_DIR/scripts/status_student_ablation.py" "$RUN_DIR"
