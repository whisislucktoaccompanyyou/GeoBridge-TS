#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
exec "$PYTHON" -B "$PROJECT/scripts/status_fives_e10_e15_counts.py" "$@"
