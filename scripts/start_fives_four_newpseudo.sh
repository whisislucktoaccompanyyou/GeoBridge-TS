#!/usr/bin/env bash
set -euo pipefail

PROJECT=$(cd "$(dirname "$0")/.." && pwd)
cd "$PROJECT"
PYTHON=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
RUN_DIR="$PROJECT/runs/fives_four_methods_20261220_newpseudo"
CONFIG="$PROJECT/config/fives_four_methods_newpseudo.json"
MANIFEST="$RUN_DIR/data/kaggle_replaced.jsonl"
AUDIT_MANIFEST="$RUN_DIR/data/kaggle_replaced_audit.jsonl"
LAUNCH_LOG="$RUN_DIR/launcher.log"

mkdir -p "$RUN_DIR/data"
if [[ ! -s "$MANIFEST" ]]; then
  "$PYTHON" -B scripts/build_replacement_manifest.py --output "$MANIFEST" | tee "$RUN_DIR/replacement_manifest.log"
fi
if [[ ! -s "$AUDIT_MANIFEST" ]]; then
  cp "$MANIFEST" "$AUDIT_MANIFEST"
fi

if [[ -s "$RUN_DIR/server_status.json" ]]; then
  state=$($PYTHON - "$RUN_DIR/server_status.json" <<'PY'
import json,sys
try: print(json.load(open(sys.argv[1])).get('state',''))
except Exception: print('')
PY
)
  if [[ "$state" == "preparing" || "$state" == "running" ]]; then
    echo "已经在运行，查看进度：bash scripts/status_fives_four_methods.sh $RUN_DIR --watch 30"
    exit 0
  fi
fi

cat > "$RUN_DIR/launcher_command.txt" <<EOF
$PYTHON -B scripts/run_fives_four_methods.py --foreground --config $CONFIG --gpus 0,1
EOF

nohup setsid bash -c '
  set -uo pipefail
  cd "$1"
  PYTHON="$2"
  CONFIG="$3"
  RUN_DIR="$4"
  "$PYTHON" -B scripts/run_fives_four_methods.py --foreground --config "$CONFIG" --gpus 0,1
  rc=$?
  if [[ $rc -eq 0 ]]; then
    cd "$RUN_DIR"
    "$PYTHON" -B "$1/scripts/export_fives_four_table.py" "$RUN_DIR" >> "$RUN_DIR/launcher.log" 2>&1
    export_rc=$?
    [[ $export_rc -eq 0 ]] || rc=$export_rc
  fi
  printf "[%s] launcher exit code %s\\n" "$(date "+%F %T")" "$rc" >> "$RUN_DIR/launcher.log"
  exit "$rc"
' _ "$PROJECT" "$PYTHON" "$CONFIG" "$RUN_DIR" >> "$LAUNCH_LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$RUN_DIR/launcher.pid"
echo "已启动后台主进程 PID=$PID"
echo "两张 GPU：0,1 并行"
echo "进度命令：bash scripts/status_fives_four_methods.sh $RUN_DIR --watch 30"
echo "日志命令：tail -f $RUN_DIR/launcher.log"
