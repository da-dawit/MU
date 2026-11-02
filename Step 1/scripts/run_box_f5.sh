#!/usr/bin/env bash
# OBS 5.269 on box F, from "Step 1", beside run_box_f4.sh: P_turn (tag PPT, results/cw5_practised_turn): the practised
# memory (results/cw5_practice, OBS 5.265) with ADR-E80's body, --H 150, MU_TURN=2 and MU_TURN_LEAD=1 (the turn leads
# as a carry does), every step logged; paired with P_practised (PPR, results/cw5_practised) run on this machine.
# Env: CWPY, CHAINS (tests at once, default 5), NO_WB=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxf5; mkdir -p $C/logs results/cw5_practised_turn
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxf5 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxf5 --until $C/done results/cw5_practised_turn $C/logs > $C/logs/wb_stream.txt 2>&1 & )
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1"
log "P_turn started"
CWPY=$CWPY TURN=2 GDIR=results/cw5_practice LIFE=P ARM_ENV="$BODY MU_TURN_LEAD=1 CW_STEP_LOG=2" TEST_ARGS="--H 150" \
  TAG=PPT OUTD=cw5_practised_turn CHAINS=${CHAINS:-5} bash scripts/run_cw_turn_test.sh
log "P_turn done"; log "all done"; touch $C/done
