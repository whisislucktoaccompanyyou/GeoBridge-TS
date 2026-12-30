#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON=${GEOBRIDGE_PYTHON:-/home/WVK/anaconda3/bin/python}
MANUAL="$PROJECT/runs/e14b_manual_only_20261224"
MAIN="$PROJECT/runs/fives_e10_e15_20261223_counts_0_4_8_16_32_580"
while true; do
  STATE=$($PYTHON - <<PY
import json
from pathlib import Path
p=Path(r'''$MANUAL/server_status.json''')
try: print(json.loads(p.read_text()).get('state',''))
except Exception: print('')
PY
)
  if [[ "$STATE" == completed ]]; then
    exec "$PYTHON" -u "$PROJECT/scripts/run_fives_e10_e15_counts.py" --run-dir "$MAIN" --gpus 0,1 --resume
  fi
  sleep 30
done
