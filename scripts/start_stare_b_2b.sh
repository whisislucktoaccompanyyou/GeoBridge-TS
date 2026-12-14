#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export GEOBRIDGE_SOURCE_RUN=${GEOBRIDGE_SOURCE_RUN:-"$PROJECT_DIR/runs/geobridge_ts/cross_20261202/stare_to_drive"}
export GEOBRIDGE_RUN_DIR=${GEOBRIDGE_RUN_DIR:-"$PROJECT_DIR/runs/geobridge_ts/cross_20261202/stare_to_drive_b_2b"}
export GEOBRIDGE_SESSION=${GEOBRIDGE_SESSION:-geobridge-stare-b-2b}
exec bash "$PROJECT_DIR/scripts/start_round_b_2b.sh" "$@"
