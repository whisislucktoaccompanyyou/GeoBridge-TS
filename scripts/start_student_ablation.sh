#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON_BIN=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
RUN_DIR=${GEOBRIDGE_RUN_DIR:-"$PROJECT_DIR/runs/geobridge_ts/student_ablation_8k_20261215"}
SOURCE_RUN=${GEOBRIDGE_SOURCE_RUN:-"$PROJECT_DIR/runs/geobridge_ts/joint_8k_20261214"}
CACHE_RUN=${GEOBRIDGE_CACHE_RUN:-"$PROJECT_DIR/runs/geobridge_ts/joint_8k_2b_compare_20261215"}
SESSION=${GEOBRIDGE_SESSION:-geobridge-student-ablation}
GPU=${GEOBRIDGE_GPU:-0}
cd "$PROJECT_DIR"
if [[ " ${*} " == *" --help "* || " ${*} " == *" --check-only "* ]]; then
    exec env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        "$PYTHON_BIN" -B scripts/run_student_ablation.py --source-run "$SOURCE_RUN" \
        --cache-run "$CACHE_RUN" --run-dir "$RUN_DIR" "$@"
fi
command -v tmux >/dev/null
if tmux has-session -t "=$SESSION" 2>/dev/null; then
    printf '任务已在运行：%s\n查看进度：bash scripts/status_student_ablation.sh\n' "$SESSION"
    exit 1
fi
mapfile -t DIRECTORIES < <("$PYTHON_BIN" - "$RUN_DIR" "$SOURCE_RUN" "$CACHE_RUN" "$@" <<'PY'
import argparse
from pathlib import Path
import sys
run, source, cache, *extra = sys.argv[1:]
p = argparse.ArgumentParser(add_help=False)
p.add_argument('--run-dir', default=run)
p.add_argument('--source-run', default=source)
p.add_argument('--cache-run', default=cache)
a, _ = p.parse_known_args(extra)
for value in (a.run_dir, a.source_run, a.cache_run):
    print(Path(value).resolve())
PY
)
RUN_DIR=${DIRECTORIES[0]}
ARGUMENTS=(--source-run "${DIRECTORIES[1]}" --cache-run "${DIRECTORIES[2]}" --run-dir "$RUN_DIR" "$@")
env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    "$PYTHON_BIN" -B scripts/run_student_ablation.py "${ARGUMENTS[@]}" --check-only
mkdir -p "$RUN_DIR"
COMMAND=$("$PYTHON_BIN" - "$GPU" "$PYTHON_BIN" "$PROJECT_DIR/scripts/run_student_ablation.py" "$RUN_DIR" "${ARGUMENTS[@]}" <<'PY'
import shlex
import sys
gpu, python, script, run, *arguments = sys.argv[1:]
command = ['env', 'CUDA_VISIBLE_DEVICES='+gpu, 'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2',
           python, '-B', '-u', script, *arguments]
print('exec '+shlex.join(command)+' >> '+shlex.quote(run+'/console.log')+' 2>&1')
PY
)
tmux new-session -d -s "$SESSION" -c "$PROJECT_DIR" "$COMMAND"
printf '已启动 S0/S1/S2，每组默认2000步（依次运行）；物理GPU：%s\n运行目录：%s\n' "$GPU" "$RUN_DIR"
printf '进度（含预计完成时间）：bash scripts/status_student_ablation.sh %q\n' "$RUN_DIR"
printf '实时日志：tail -n 30 -f %q/console.log\n' "$RUN_DIR"
