#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
"${GEOBRIDGE_PYTHON:-python}" -B scripts/run_fives_pseudo_only.py --status "$@"
if [[ -f runs/e9.pid ]]; then
  pid=$(cat runs/e9.pid)
  if [[ -d "/proc/$pid" ]]; then
    echo "pid_present=true pid=$pid"
  else
    echo "pid_present=false pid=$pid"
  fi
fi
