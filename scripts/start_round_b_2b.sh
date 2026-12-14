#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON_BIN=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
SOURCE_RUN=${GEOBRIDGE_SOURCE_RUN:-"$PROJECT_DIR/runs/geobridge_ts/cross_20261202/round_joint"}
RUN_DIR=${GEOBRIDGE_RUN_DIR:-"$PROJECT_DIR/runs/geobridge_ts/cross_20261202/round_joint_b_2b"}
SESSION=${GEOBRIDGE_SESSION:-geobridge-round-b-2b}
GPU=${GEOBRIDGE_GPU:-1}

command -v tmux >/dev/null
if tmux has-session -t "=$SESSION" 2>/dev/null; then
    printf '已有会话 %s\n' "$SESSION"
    exit 1
fi
ARGUMENTS=(--source-run "$SOURCE_RUN" --run-dir "$RUN_DIR" --phase g0
    --device cuda:0 --g0-steps 1500 --discriminator-lr-scale 0.25
    --validate-every 250 --checkpoint-every 250 --gradient-diagnostics-every 250
    --monitor-samples 16 --diagnostic-samples 16 --diagnostic-seeds 3 "$@")
cd "$PROJECT_DIR"
env CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" -B scripts/run_b_improvement.py \
    "${ARGUMENTS[@]}" --preflight-only |
    "$PYTHON_BIN" -c 'import json,sys; d=json.load(sys.stdin); print("阶段",d["phase"],"训练预算",d["training_steps"],"判别器学习率",d["config"]["training"]["discriminator_lr"])'

mkdir -p "$RUN_DIR"
COMMAND=$(
    "$PYTHON_BIN" - "$GPU" "$PYTHON_BIN" "$PROJECT_DIR/scripts/run_b_improvement.py" "$RUN_DIR" "${ARGUMENTS[@]}" <<'PY'
import shlex
import sys
gpu, python, script, run, *arguments = sys.argv[1:]
command = ['env', 'CUDA_VISIBLE_DEVICES='+gpu, 'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2',
           python, '-B', '-u', script, *arguments]
print('exec '+shlex.join(command)+' >> '+shlex.quote(run+'/console.log')+' 2>&1')
PY
)
tmux new-session -d -s "$SESSION" -c "$PROJECT_DIR" "$COMMAND"
printf '已启动 %s，物理 GPU %s\n日志 %s/console.log\n状态 %s/status.json\n' "$SESSION" "$GPU" "$RUN_DIR" "$RUN_DIR"
