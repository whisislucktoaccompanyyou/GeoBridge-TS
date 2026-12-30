#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
RUN_DIR=${GEOBRIDGE_E13_RUN_DIR:-$PROJECT/runs/fives_e13_20261223_all_new}
GPUS=${GEOBRIDGE_GPUS:-0,1}
cd "$PROJECT"
mkdir -p "$RUN_DIR"
if [[ ! -f "$PROJECT/../kaggle(good)/FR_UNet_audit/part_01/complete.json" ]]; then
  echo "开始补齐 part_01 FR-UNet 概率文件，先做十张一致性检查"
  env CUDA_VISIBLE_DEVICES="${GEOBRIDGE_PROB_GPU:-0}" "$PYTHON" -B scripts/fr_unet/complete_part01_probabilities.py --check-count 10
  env CUDA_VISIBLE_DEVICES="${GEOBRIDGE_PROB_GPU:-0}" "$PYTHON" -B scripts/fr_unet/complete_part01_probabilities.py --check-count 10 --run
fi
exec "$PYTHON" -B scripts/run_fives_e10_e15.py --config config/fives_e13_512.json \
  --run-dir "$RUN_DIR" --gpus "$GPUS" --include-e13 --only-e13 "$@"
