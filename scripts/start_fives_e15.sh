#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
MODE=${1:-C}; shift || true
RUN_DIR=${GEOBRIDGE_E15_RUN_DIR:-$PROJECT/runs/fives_e15_${MODE}_20261222}
GPU=${GEOBRIDGE_GPU:-0}
cd "$PROJECT"
mkdir -p "$RUN_DIR"
nohup setsid env CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -B -u scripts/run_fives_e15_fr_unet.py \
  --mode "$MODE" --run-dir "$RUN_DIR" --device cuda:0 "$@" \
  >> "$RUN_DIR/console.log" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$RUN_DIR/pid"
echo "已启动 E15-$MODE，PID=$PID，日志 $RUN_DIR/console.log"
