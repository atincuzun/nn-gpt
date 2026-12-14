#!/bin/bash
# Continue the q3 program (bank -> noise -> 5 outer loops -> final exam).
# Finished steps are skipped; an interrupted step resumes from its gate store.
#   setsid nohup moe_experiments/q3_scripts/resume_q3.sh >> logs/gatex/dispatch_q3full.log 2>&1 < /dev/null &
# Pause before the next step: touch logs/gatex/HOLD
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"
mkdir -p logs/gatex
rm -f logs/gatex/HOLD
hold() {
  if [ -f logs/gatex/HOLD ]; then
    echo "[CHAIN] $(date '+%F %T') HOLD file present before $1; stopping"; exit 0
  fi
}
echo "[CHAIN] $(date '+%F %T') resume: bank (skipped if complete)"
$PY -u moe_experiments/gatex.py --stages q3 --only q3/bank --retries 1
hold "noise"
echo "[CHAIN] $(date '+%F %T') real noise re-measures"
$PY -u moe_experiments/gatex.py --stages q3 --only q3/noise_r0 q3/noise_r1 q3/noise_r2 --retries 1
hold "outer loops"
echo "[CHAIN] $(date '+%F %T') real outer loops"
$PY -u moe_experiments/gatex.py --stages q3 --only q3/loop_nosft q3/loop_off q3/loop_frozen q3/loop_persist q3/loop_stack --retries 1
hold "final exam"
echo "[CHAIN] $(date '+%F %T') final exam"
exec $PY -u moe_experiments/gatex.py --stages x3 --retries 1
