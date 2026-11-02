#!/usr/bin/env bash
# OBS 5.273 on box F, from "Step 1", beside run_box_dx.sh: P_lift (tag PLS): the practised memory (results/cw5_practice),
# ADR-E80's body, --H 150 and MU_LIFT_STRAIGHT=1, development worlds, five lives, every CausalWorld task: picking (every
# step logged) and pushing (results/cw5_lift; paired with PPR), pick_and_place and stacking2 (results/cw5_lift_other;
# paired with XPR). Env: CWPY, CHAINS (tests at once per invocation, default 5), NO_WB=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxdx2; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
OUTS="results/cw5_lift_pick results/cw5_lift results/cw5_lift_other"; mkdir -p $OUTS
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxdx2 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxdx2 --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 MU_LIFT_STRAIGHT=1"
CH=${CHAINS:-5}
log "started: P_lift on picking, pushing, pick_and_place and stacking2"
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice LIFE=P ARM_ENV="$BODY CW_STEP_LOG=2" TEST_ARGS="--H 150" TASKS=picking \
    TAG=PLS OUTD=cw5_lift_pick CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "P_lift picking done" ) &
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice LIFE=P ARM_ENV="$BODY" TEST_ARGS="--H 150" TASKS=pushing \
    TAG=PLS OUTD=cw5_lift CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "P_lift pushing done" ) &
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice LIFE=P ARM_ENV="$BODY" TEST_ARGS="--H 150" TASKS="pick_and_place stacking2" \
    TAG=PLS OUTD=cw5_lift_other CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "P_lift pick_and_place, stacking2 done" ) &
wait
log "all done"; touch $C/done
