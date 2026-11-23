#!/usr/bin/env bash
# OBS 5.286's confirmation on box F, from "Step 1": the new configuration (CNEW: PV2's lives with the felt judge, the
# results/cw5_jd setup) against the one before today (CPREV: results/cw5_practice lives), picking and pick-and-place,
# fresh development worlds 10,000 i + 500...509 (CW_DEV_FROM=500, FINAL=10), five lives, both arms at once.
# Touches results/cw5_cf/done.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; export CW_PY=$CWPY
O=results/cw5_cf; mkdir -p $O/logs
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 MU_LIFT_GUIDE=1"
log() { echo "$(date -u +%H:%M:%S) $*" >> $O/logs/queue.log; }
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name cw5_cf " > /dev/null || \
  ( $PY scripts/wb_stream.py --name cw5_cf --until $O/done $O results/cw5_cf_new results/cw5_cf_prev > $O/logs/wb_stream.txt 2>&1 & )
log "started: CNEW and CPREV on fresh worlds (OBS 5.286)"
( CWPY=$CWPY TURN=0 GDIR=results/cw5_jd LIFE=P ARM_ENV="$BODY MU_JUDGE=auto MU_JUDGE_WORLDS=96 CW_DEV_FROM=500" \
    TEST_ARGS="--H 150" FINAL=10 TASKS="picking pick_and_place" TAG=CNEW OUTD=cw5_cf_new CHAINS=5 bash scripts/run_cw_turn_test.sh
  log "CNEW done" ) &
sleep 20
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice LIFE=P ARM_ENV="$BODY CW_DEV_FROM=500" \
    TEST_ARGS="--H 150" FINAL=10 TASKS="picking pick_and_place" TAG=CPREV OUTD=cw5_cf_prev CHAINS=5 bash scripts/run_cw_turn_test.sh
  log "CPREV done" ) &
wait
log "all done"; touch $O/done
