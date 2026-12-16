#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON_BIN=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
RUN_DIR=${GEOBRIDGE_RUN_DIR:-"$PROJECT_DIR/runs/geobridge_ts/joint_8k_2b_compare_20261215"}
RESULTS_DIR=${GEOBRIDGE_RESULTS_DIR:-"$PROJECT_DIR/实验结果汇总/2026-12-15_8k_2B双方法对照"}
SOURCE_RUN=${GEOBRIDGE_SOURCE_RUN:-"$PROJECT_DIR/runs/geobridge_ts/joint_8k_20261214"}
SESSION=${GEOBRIDGE_SESSION:-geobridge-8k-2b-compare}
GPU=${GEOBRIDGE_GPU:-0}

cd "$PROJECT_DIR"
if [[ " ${*} " == *" --help "* || " ${*} " == *" --check-only "* ]]; then
    exec env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        "$PYTHON_BIN" -B scripts/run_8k_2b_comparison.py --source-run "$SOURCE_RUN" \
        --run-dir "$RUN_DIR" --results-dir "$RESULTS_DIR" "$@"
fi
command -v tmux >/dev/null
if tmux has-session -t "=$SESSION" 2>/dev/null; then
    printf '后台任务已存在：%s\n进度：bash scripts/status_8k_2b_comparison.sh\n' "$SESSION"
    exit 1
fi
# Resolve CLI directory overrides once, so logs and the runner use the same paths.
mapfile -t DIRECTORIES < <("$PYTHON_BIN" - "$RUN_DIR" "$RESULTS_DIR" "$SOURCE_RUN" "$@" <<'PY'
import argparse
from pathlib import Path
import sys
run, results, source, *extra = sys.argv[1:]
p=argparse.ArgumentParser(add_help=False)
p.add_argument('--run-dir', default=run)
p.add_argument('--results-dir', default=results)
p.add_argument('--source-run', default=source)
a,_=p.parse_known_args(extra)
for value in (a.run_dir,a.results_dir,a.source_run): print(Path(value).resolve())
PY
)
RUN_DIR=${DIRECTORIES[0]}
RESULTS_DIR=${DIRECTORIES[1]}
SOURCE_RUN=${DIRECTORIES[2]}
ARGUMENTS=(--source-run "$SOURCE_RUN" --run-dir "$RUN_DIR" --results-dir "$RESULTS_DIR" --device cuda:0 "$@")
env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    "$PYTHON_BIN" -B scripts/run_8k_2b_comparison.py "${ARGUMENTS[@]}" --check-only
mkdir -p "$RUN_DIR"
COMMAND=$("$PYTHON_BIN" - "$GPU" "$PYTHON_BIN" "$PROJECT_DIR/scripts/run_8k_2b_comparison.py" "$RUN_DIR" "${ARGUMENTS[@]}" <<'PY'
import shlex
import sys
gpu,python,script,run,*arguments=sys.argv[1:]
command=['env','CUDA_VISIBLE_DEVICES='+gpu,'OMP_NUM_THREADS=2','MKL_NUM_THREADS=2',python,'-B','-u',script,*arguments]
print('exec '+shlex.join(command)+' >> '+shlex.quote(run+'/console.log')+' 2>&1')
PY
)
tmux new-session -d -s "$SESSION" -c "$PROJECT_DIR" "$COMMAND"
printf '已启动两种方法，tmux 会话：%s，物理 GPU：%s\n运行目录：%s\n结果目录：%s\n' "$SESSION" "$GPU" "$RUN_DIR" "$RESULTS_DIR"
printf '日志：tail -f %q/console.log\n进度：bash scripts/status_8k_2b_comparison.sh\n' "$RUN_DIR"
