#!/usr/bin/env bash
set -euo pipefail
project=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec "${GEOBRIDGE_PYTHON:-python3}" -u "$project/scripts/run_method_suite.py" "$@"
