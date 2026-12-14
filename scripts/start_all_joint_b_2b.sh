#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export GEOBRIDGE_SOURCE_RUN=${GEOBRIDGE_SOURCE_RUN:-"$PROJECT_DIR/runs/geobridge_ts/cross_20261203/all_joint"}
export GEOBRIDGE_RUN_DIR=${GEOBRIDGE_RUN_DIR:-"$PROJECT_DIR/runs/geobridge_ts/cross_20261203/all_joint_b_2b"}
export GEOBRIDGE_SESSION=${GEOBRIDGE_SESSION:-geobridge-all-joint-b-2b}
export GEOBRIDGE_GPU=${GEOBRIDGE_GPU:-0}
exec bash "$PROJECT_DIR/scripts/start_round_b_2b.sh" "$@"
