#!/usr/bin/env bash
# OBS 5.274 on box F, from "Step 1", beside run_box_dx.sh and run_box_dx2.sh: P_holdon (tag PHO): the practised memory
# (results/cw5_practice), ADR-E80's body, --H 150 and MU_HOLD_ON=1, development worlds, five lives, picking and pushing
# (results/cw5_holdon; paired with PPR). Env: CWPY, CHAINS (tests at once, default 5), NO_WB=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxdx3; mkdir -p $C/logs results/cw5_holdon
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxdx3 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxdx3 --until $C/done results/cw5_holdon $C/logs > $C/logs/wb_stream.txt 2>&1 & )
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 MU_HOLD_ON=1"
log "started: P_holdon on picking and pushing"
CWPY=$CWPY TURN=0 GDIR=results/cw5_practice LIFE=P ARM_ENV="$BODY" TEST_ARGS="--H 150" TAG=PHO OUTD=cw5_holdon \
  CHAINS=${CHAINS:-5} bash scripts/run_cw_turn_test.sh
log "P_holdon done"; log "all done"; touch $C/done
