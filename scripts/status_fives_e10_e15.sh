#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
RUN_DIR=${1:-$PROJECT/runs/fives_e10_e15_20261222_all_new}
if [[ "${1:-}" == */* || "${1:-}" == runs/* ]]; then shift || true; fi
exec python "$PROJECT/scripts/status_fives_e10_e15.py" "$RUN_DIR" "$@"
