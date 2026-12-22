#!/usr/bin/env bash
set -euo pipefail

PROJECT=$(cd "$(dirname "$0")/.." && pwd)
cd "$PROJECT"
PYTHON=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
CONFIG=${FIVES_E6_E8_CONFIG:-$PROJECT/config/fives_e6_e8.json}
RUN_DIR=${FIVES_E6_E8_RUN:-$PROJECT/runs/fives_e6_e8_20261221_initial}
GPUS=${FIVES_E6_E8_GPUS:-0,1}
LOG="$RUN_DIR/launcher.log"
STATUS="$RUN_DIR/server_status.json"

mkdir -p "$RUN_DIR"
resume_requested=false
for argument in "$@"; do
  [[ "$argument" == "--resume" ]] && resume_requested=true
done
if [[ -s "$STATUS" ]]; then
  state=$($PYTHON - "$STATUS" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1], encoding='utf-8')).get('state', ''))
except Exception:
    print('')
PY
  )
  if [[ "$state" == "preparing" || "$state" == "running" ]]; then
    echo "E6-E8 已在运行"
    echo "查询：bash scripts/status_fives_e6_e8.sh $RUN_DIR"
    exit 0
  fi
  if [[ "$state" == "completed" && "$resume_requested" != true ]]; then
    echo "该批次已完成，若需重新检查或恢复请显式加 --resume：$RUN_DIR" >&2
    exit 1
  fi
  if [[ "$state" == "failed" || "$state" == "interrupted" ]] && [[ -d "$RUN_DIR/jobs" ]] && find "$RUN_DIR/jobs" -name status.json -print -quit | grep -q . && [[ "$resume_requested" != true ]]; then
    echo "该批次有未完成任务，请显式加 --resume：$RUN_DIR" >&2
    exit 1
  fi
fi

cat > "$RUN_DIR/launcher_command.txt" <<EOF
$PYTHON -B scripts/run_fives_e6_e8.py --config $CONFIG --output-dir $RUN_DIR --gpus $GPUS $*
EOF

# The fallback is shown only during data preparation. Once the plan exists,
# status_fives_e6_e8.sh replaces it with an estimate from observed task rates.
rough_finish=$($PYTHON - <<'PY'
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
print((datetime.now(ZoneInfo('Asia/Shanghai')) + timedelta(hours=4)).timestamp())
PY
)

nohup setsid bash -c 'exec "$@"' _ "$PYTHON" -B -u "$PROJECT/scripts/run_fives_e6_e8.py" \
  --config "$CONFIG" --output-dir "$RUN_DIR" --gpus "$GPUS" "$@" \
  >> "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$RUN_DIR/launcher.pid"
printf '{"rough_finish_at": %s}\n' "$rough_finish" > "$RUN_DIR/launcher_meta.json"
echo "已启动 E6-E8，后台 PID=$PID，GPU=$GPUS"
echo "日志：tail -f $LOG"
echo "查询（含北京时间结束时间）：bash scripts/status_fives_e6_e8.sh $RUN_DIR"
