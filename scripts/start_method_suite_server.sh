#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
cd "$project"
exec "${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}" -B -u scripts/run_method_suite_server.py "$@"
