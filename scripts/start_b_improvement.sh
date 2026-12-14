#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
RUN_DIR=${GEOBRIDGE_RUN_DIR:-"$PROJECT_DIR/runs/geobridge_ts/kaggle_b_stability"}
SESSION_NAME=${GEOBRIDGE_SESSION:-geobridge-b-stability}
PYTHON_BIN=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}

command -v tmux >/dev/null
"$PYTHON_BIN" -c 'import torch, scipy, skimage, PIL'
RUN_DIR=$(
    "$PYTHON_BIN" - "$PROJECT_DIR" "$RUN_DIR" "$@" <<'PY'
import argparse
from pathlib import Path
import sys
project, default, *arguments = sys.argv[1:]
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--run-dir', default=default)
args, _ = parser.parse_known_args(arguments)
print((Path(project)/args.run_dir).resolve())
PY
)
if tmux has-session -t "=$SESSION_NAME" 2>/dev/null; then
    printf '已有会话 %s，请先查看日志或连接该会话。\n' "$SESSION_NAME"
    exit 1
fi
cd "$PROJECT_DIR"
"$PYTHON_BIN" scripts/run_b_improvement.py --run-dir "$RUN_DIR" "$@" --preflight-only |
    "$PYTHON_BIN" -c 'import json,sys; d=json.load(sys.stdin); print("启动阶段", d["phase"], "，训练预算", d["training_steps"])'
mkdir -p "$RUN_DIR"
COMMAND=$(
    "$PYTHON_BIN" - "$PYTHON_BIN" "$PROJECT_DIR/scripts/run_b_improvement.py" "$RUN_DIR" "$@" <<'PY'
import shlex
import sys
python, script, folder, *arguments = sys.argv[1:]
command = shlex.join([python, '-u', script, '--run-dir', folder, *arguments])
print('exec ' + command + ' >> ' + shlex.quote(folder + '/console.log') + ' 2>&1')
PY
)
tmux new-session -d -s "$SESSION_NAME" -c "$PROJECT_DIR" "$COMMAND"
printf '已启动 tmux 会话 %s，SSH 断开后继续运行。\n' "$SESSION_NAME"
printf '日志查看命令\ntail -f %q/console.log\n' "$RUN_DIR"
printf '状态文件\n%s/status.json\n' "$RUN_DIR"
