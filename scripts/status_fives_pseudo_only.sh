#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${GEOBRIDGE_PYTHON:-python}" -B scripts/run_fives_pseudo_only.py --status "$@"
