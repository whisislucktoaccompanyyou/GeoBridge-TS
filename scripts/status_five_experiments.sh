#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
while true; do
    env -u FIVE_ROOT /home/WVK/anaconda3/bin/python -B -m five.scheduler --status
    if [[ "${1:-}" != --watch ]]; then break; fi
    sleep 10
done
