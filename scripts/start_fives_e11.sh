#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
SIZE=${1:-768}
case "$SIZE" in
  768) LABEL=A ;;
  1024) LABEL=B ;;
  *) echo '用法: start_fives_e11.sh 768|1024' >&2; exit 2 ;;
esac
shift || true
RUN_DIR=${GEOBRIDGE_E11_RUN_DIR:-$PROJECT/runs/fives_e11_${LABEL}_20261222_all_new}
GPUS=${GEOBRIDGE_GPUS:-0,1}
cd "$PROJECT"
exec "$PYTHON" -B scripts/run_fives_e10_e15.py --config "config/fives_e11_${LABEL}.json" \
  --run-dir "$RUN_DIR" --gpus "$GPUS" --only-e11 "$@"
