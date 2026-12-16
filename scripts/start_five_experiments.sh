#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
session=geobridge-five-2026
mkdir -p runs/five_experiments
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "后台队列已在运行"
else
    tmux new-session -d -s "$session" -c "$PWD" 'exec env -u FIVE_ROOT OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /home/WVK/anaconda3/bin/python -B -u -m five.scheduler >>runs/five_experiments/scheduler.log 2>&1'
    sleep 2
fi
bash scripts/status_five_experiments.sh
