#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON_BIN=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
RUN_DIR=${GEOBRIDGE_RUN_DIR:-"$PROJECT_DIR/runs/geobridge_ts/joint_8k_20261214"}
CACHE_DIR=${GEOBRIDGE_KAGGLE_CACHE:-"$PROJECT_DIR/runs/geobridge_ts/kaggle_parts_01_08"}
SESSION=${GEOBRIDGE_SESSION:-geobridge-joint-8k}
GPU=${GEOBRIDGE_GPU:-0}

# First launch trains new models. Repeating the command resumes this run.
ARGUMENTS=(--experiment all_joint --run-dir "$RUN_DIR" --kaggle-cache "$CACHE_DIR"
    --kaggle-root "$PROJECT_DIR/../kaggle(good)"
    --kaggle-parts part_01 part_02 part_03 part_04 part_05 part_06 part_07 part_08
    --drive-root "$PROJECT_DIR/../data/DRIVE"
    --stare-images "$PROJECT_DIR/../data/STARE"
    --stare-masks "$PROJECT_DIR/../data/labels-ah（stare的人工标注）"
    --device cuda:0 --g0-steps 8000 --warmup-steps 900 --bridge-steps 8000
    --student-steps 4000 --sampling-steps 10 --workers 4 "$@")

cd "$PROJECT_DIR"
if [[ " ${*} " == *" --prepare-only "* || " ${*} " == *" --check-only "* || " ${*} " == *" --help "* ]]; then
    exec env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        "$PYTHON_BIN" -B -u scripts/run_cross_dataset.py "${ARGUMENTS[@]}"
fi

command -v tmux >/dev/null
if tmux has-session -t "=$SESSION" 2>/dev/null; then
    printf '训练会话已存在 %s\n日志 %s/console.log\n' "$SESSION" "$RUN_DIR"
    exit 1
fi

# Validate the data, budget and selected GPU before detaching.
env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    "$PYTHON_BIN" -B -u scripts/run_cross_dataset.py "${ARGUMENTS[@]}" --check-only
mkdir -p "$RUN_DIR"
touch "$RUN_DIR/console.log"
COMMAND=$(
    "$PYTHON_BIN" - "$GPU" "$PYTHON_BIN" "$PROJECT_DIR/scripts/run_cross_dataset.py" "$RUN_DIR" "${ARGUMENTS[@]}" <<'PY'
import shlex
import sys
gpu, python, script, run, *arguments = sys.argv[1:]
command = ['env', 'CUDA_VISIBLE_DEVICES='+gpu, 'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2',
           python, '-B', '-u', script, *arguments]
print('exec '+shlex.join(command)+' >> '+shlex.quote(run+'/console.log')+' 2>&1')
PY
)
tmux new-session -d -s "$SESSION" -c "$PROJECT_DIR" "$COMMAND"
printf '已启动 %s，物理 GPU %s\n日志 %s/console.log\n状态 %s/status.json\n' \
    "$SESSION" "$GPU" "$RUN_DIR" "$RUN_DIR"
