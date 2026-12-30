#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec python "$PROJECT/scripts/status_fives_e11_e13_e15.py" "$@"
