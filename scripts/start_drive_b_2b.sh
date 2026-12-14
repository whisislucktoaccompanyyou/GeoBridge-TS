#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export GEOBRIDGE_SOURCE_RUN=${GEOBRIDGE_SOURCE_RUN:-"$PROJECT_DIR/runs/geobridge_ts/cross_20261202/drive_to_stare"}
export GEOBRIDGE_RUN_DIR=${GEOBRIDGE_RUN_DIR:-"$PROJECT_DIR/runs/geobridge_ts/cross_20261202/drive_to_stare_b_2b"}
export GEOBRIDGE_SESSION=${GEOBRIDGE_SESSION:-geobridge-drive-b-2b}
exec bash "$PROJECT_DIR/scripts/start_round_b_2b.sh" "$@"
