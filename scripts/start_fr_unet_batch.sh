#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
BASE="${FR_UNET_BASE:-$(cd ../kaggle\(good\) && pwd)}"
AUDIT="$BASE/FR_UNet_audit"
mkdir -p "$AUDIT"

if [[ ! -d "$BASE/part_02" || ! -d "$BASE/part_08" ]]; then
  echo "找不到 part_02 至 part_08，请设置 FR_UNET_BASE 指向 kaggle(good) 根目录" >&2
  exit 2
fi

log="${FR_UNET_LOG:-$AUDIT/run_$(date +%Y%m%d_%H%M%S)_$$.log}"
pid_file="$AUDIT/batch.pid"
python_bin="${GEOBRIDGE_PYTHON:-python}"

nohup env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  "$python_bin" -B -u scripts/fr_unet/batch.py run --base "$BASE" "$@" \
  >>"$log" 2>&1 </dev/null &
pid=$!
echo "$pid" >"$pid_file"
echo "FR-UNet PID=$pid"
echo "BASE=$BASE"
echo "日志 $log"
echo "进度 $AUDIT/progress.json"
