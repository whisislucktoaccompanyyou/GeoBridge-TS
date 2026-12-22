#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
log="runs/e9_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup "${GEOBRIDGE_PYTHON:-python}" -B -u scripts/run_fives_pseudo_only.py "$@" >>"$log" 2>&1 </dev/null &
echo "E9 PID=$!  日志 $log"
