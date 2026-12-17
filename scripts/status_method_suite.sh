#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
exec "${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}" -B "$project/scripts/status_method_suite.py" "$@"
