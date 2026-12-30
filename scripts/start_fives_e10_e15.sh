#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
RUN_DIR=${GEOBRIDGE_E10_E15_RUN_DIR:-$PROJECT/runs/fives_e10_e15_20261222_all_new}
GPUS=${GEOBRIDGE_GPUS:-0,1}
cd "$PROJECT"
exec "$PYTHON" -B scripts/run_fives_e10_e15.py --config config/fives_e10_e15_512.json \
  --run-dir "$RUN_DIR" --gpus "$GPUS" "$@"
