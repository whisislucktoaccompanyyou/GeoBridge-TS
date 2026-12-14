#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export GEOBRIDGE_RUN_DIR=${GEOBRIDGE_RUN_DIR:-"$PROJECT_DIR/runs/geobridge_ts/cross_20261203/all_joint"}
export GEOBRIDGE_SESSION=${GEOBRIDGE_SESSION:-geobridge-all-joint}
export GEOBRIDGE_GPU=${GEOBRIDGE_GPU:-0}
exec bash "$PROJECT_DIR/scripts/start_cross_dataset.sh" all_joint "$@"
