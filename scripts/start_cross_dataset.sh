#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON_BIN=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
EXPERIMENT=${1:?请指定 drive_to_stare、stare_to_drive、round_joint 或 all_joint}
shift
case "$EXPERIMENT" in
    drive_to_stare|stare_to_drive|round_joint|all_joint) ;;
    *) printf '未知实验 %s\n' "$EXPERIMENT"; exit 1 ;;
esac
if [ "$EXPERIMENT" = round_joint ]; then
    SELECTION=${GEOBRIDGE_ROUND_SELECTION:-"$PROJECT_DIR/runs/geobridge_ts/cross_20261202/round_screening/selection.json"}
    set -- --round-selection "$SELECTION" "$@"
fi
GPU=${GEOBRIDGE_GPU:-1}
RUN_DIR=${GEOBRIDGE_RUN_DIR:-"$PROJECT_DIR/runs/geobridge_ts/cross_20261202/$EXPERIMENT"}
SESSION=${GEOBRIDGE_SESSION:-"geobridge-$EXPERIMENT"}
command -v tmux >/dev/null
if tmux has-session -t "=$SESSION" 2>/dev/null; then
    printf '实验会话已存在 %s\n' "$SESSION"
    exit 1
fi
mkdir -p "$RUN_DIR"
COMMAND=$(
    "$PYTHON_BIN" - "$GPU" "$PYTHON_BIN" "$PROJECT_DIR/scripts/run_cross_dataset.py" "$EXPERIMENT" "$RUN_DIR" "$@" <<'PY'
import shlex
import sys
gpu, python, script, experiment, run, *arguments = sys.argv[1:]
command = ['env', 'CUDA_VISIBLE_DEVICES='+gpu, 'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2',
           python, '-B', '-u', script, '--experiment', experiment, '--run-dir', run,
           '--device', 'cuda:0', *arguments]
print('exec '+shlex.join(command)+' >> '+shlex.quote(run+'/console.log')+' 2>&1')
PY
)
tmux new-session -d -s "$SESSION" -c "$PROJECT_DIR" "$COMMAND"
printf '已启动 %s，物理 GPU %s\n日志 %s/console.log\n状态 %s/status.json\n' "$SESSION" "$GPU" "$RUN_DIR" "$RUN_DIR"
