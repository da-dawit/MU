#!/usr/bin/env bash
# OBS 5.275 on box F, from "Step 1", beside run_box_dx.sh and run_box_dx2.sh: MU_RECALL_TASK=1 (a practised try is recalled
# only in its task), development worlds, five lives: P_recall (tag PRT, the practised designed-clip children) on picking
# and pushing (results/cw5_recall; paired with PPR) and pick_and_place (results/cw5_recall_pp; paired with XPR); PL_recall
# (tag PLRT, the practised learned-grip children) on pushing and picking (results/cw5_pl_recall; paired with PLPR).
# Env: CWPY, CHAINS (tests at once per invocation, default 5), NO_WB=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxdx4; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
OUTS="results/cw5_recall results/cw5_recall_pp results/cw5_pl_recall"; mkdir -p $OUTS
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxdx4 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxdx4 --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 MU_RECALL_TASK=1"
CH=${CHAINS:-5}
log "started: task-aware recall on P (picking, pushing, pick_and_place) and PL (pushing, picking)"
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice LIFE=P ARM_ENV="$BODY" TEST_ARGS="--H 150" TAG=PRT OUTD=cw5_recall \
    CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "P_recall picking, pushing done" ) &
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice_pl LIFE=PL ARM_ENV="MU_GRIP_PARTS=2 $BODY" TEST_ARGS="--H 150" TASKS="pushing picking" \
    TAG=PLRT OUTD=cw5_pl_recall CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "PL_recall done" ) &
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice LIFE=P ARM_ENV="$BODY" TEST_ARGS="--H 150" TASKS=pick_and_place TAG=PRT \
    OUTD=cw5_recall_pp CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "P_recall pick_and_place done" ) &
wait
log "all done"; touch $C/done
