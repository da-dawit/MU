#!/usr/bin/env bash
# OBS 5.276 and 5.277 on box F, from "Step 1": P_guide (tag PLG, MU_LIFT_GUIDE=1) on picking (results/cw5_guide; paired
# with PPR); P_tilt (tag PTE, MU_TILT_EASE=1) on picking and pushing (results/cw5_tilt; paired with PPR) and
# pick_and_place (results/cw5_tilt_pp; paired with XPR). The practised memory (results/cw5_practice), ADR-E80's body,
# --H 150, development worlds, five lives. Env: CWPY, CHAINS (tests at once per invocation, default 5), NO_WB=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxdx5; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
OUTS="results/cw5_guide results/cw5_tilt results/cw5_tilt_pp"; mkdir -p $OUTS
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxdx5 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxdx5 --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1"
CH=${CHAINS:-5}
log "started: P_guide (picking); P_tilt (picking, pushing, pick_and_place)"
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice LIFE=P ARM_ENV="$BODY MU_LIFT_GUIDE=1" TEST_ARGS="--H 150" TASKS=picking \
    TAG=PLG OUTD=cw5_guide CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "P_guide done" ) &
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice LIFE=P ARM_ENV="$BODY MU_TILT_EASE=1" TEST_ARGS="--H 150" \
    TAG=PTE OUTD=cw5_tilt CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "P_tilt picking, pushing done" ) &
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice LIFE=P ARM_ENV="$BODY MU_TILT_EASE=1" TEST_ARGS="--H 150" TASKS=pick_and_place \
    TAG=PTE OUTD=cw5_tilt_pp CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "P_tilt pick_and_place done" ) &
wait
log "all done"; touch $C/done
