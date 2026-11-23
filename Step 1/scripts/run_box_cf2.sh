#!/usr/bin/env bash
# OBS 5.286's second part on box F, from "Step 1": pushing and stacking2 on the same fresh worlds (CW_DEV_FROM=500,
# FINAL=10), CNEW2 (the felt judge's configuration) and CPREV2 (the one before today); waits for the first part.
# Touches results/cw5_cf2/done.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; export CW_PY=$CWPY
O=results/cw5_cf2; mkdir -p $O/logs
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 MU_LIFT_GUIDE=1"
log() { echo "$(date -u +%H:%M:%S) $*" >> $O/logs/queue.log; }
log "waiting for the first part (OBS 5.286)"
until [ -f results/cw5_cf/done ]; do sleep 30; done
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name cw5_cf2 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name cw5_cf2 --until $O/done $O results/cw5_cf2_new results/cw5_cf2_prev > $O/logs/wb_stream.txt 2>&1 & )
log "started: CNEW2 and CPREV2"
( CWPY=$CWPY TURN=0 GDIR=results/cw5_jd LIFE=P ARM_ENV="$BODY MU_JUDGE=auto MU_JUDGE_WORLDS=96 CW_DEV_FROM=500" \
    TEST_ARGS="--H 150" FINAL=10 TASKS="pushing stacking2" TAG=CNEW2 OUTD=cw5_cf2_new CHAINS=5 bash scripts/run_cw_turn_test.sh
  log "CNEW2 done" ) &
sleep 20
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice LIFE=P ARM_ENV="$BODY CW_DEV_FROM=500" \
    TEST_ARGS="--H 150" FINAL=10 TASKS="pushing stacking2" TAG=CPREV2 OUTD=cw5_cf2_prev CHAINS=5 bash scripts/run_cw_turn_test.sh
  log "CPREV2 done" ) &
wait
log "all done"; touch $O/done
