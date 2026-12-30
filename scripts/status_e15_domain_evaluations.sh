#!/usr/bin/env bash
set -eu
PROJECT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
exec "$PYTHON" -B "$PROJECT/scripts/status_e15_domain_evaluations.py" "$@"
