#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
BASE="${FR_UNET_BASE:-$(cd ../kaggle\(good\) && pwd)}"
AUDIT="$BASE/FR_UNet_audit"
PID_FILE="$AUDIT/batch.pid"

if [[ -f "$AUDIT/progress.json" ]]; then
  cat "$AUDIT/progress.json"
else
  echo '{"state":"not_started","message":"尚无 progress.json"}'
fi

if [[ -f "$PID_FILE" ]]; then
  pid=$(cat "$PID_FILE")
  if [[ -d "/proc/$pid" ]]; then
    echo "pid_present=true pid=$pid"
  else
    echo "pid_present=false pid=$pid"
  fi
fi

if [[ -f "$AUDIT/last_run.json" ]]; then
  echo '-- last_run.json --'
  cat "$AUDIT/last_run.json"
fi
