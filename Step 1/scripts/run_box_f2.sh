#!/usr/bin/env bash
# OBS 5.266 on box F, from "Step 1", beside run_box_f.sh (launch_box_f2.sh stages and starts it): P_slide (tag PSL,
# results/cw5_slide), each life's own memory with ADR-E80's body, MU_GRIP_SLIDE=1 and --H 150, every step logged, on the
# development worlds. It starts once OBS 5.265's P_far (results/cw5_far_b, its control) is done, on the same machine.
# Env: CWPY, CHAINS (tests at once, default 5), NO_WB=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxf2; mkdir -p $C/logs results/cw5_slide
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxf2 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxf2 --until $C/done results/cw5_slide $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
log "waiting for P_far (results/cw5_far_b/done)"
while [ ! -f results/cw5_far_b/done ]; do sleep 30; done
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1"
log "P_slide started"
CWPY=$CWPY TURN=0 ARM_ENV="$BODY MU_GRIP_SLIDE=1 CW_STEP_LOG=2" TEST_ARGS="--H 150" TAG=PSL OUTD=cw5_slide \
  CHAINS=${CHAINS:-5} bash scripts/run_cw_turn_test.sh
log "P_slide done"; log "all done"; touch $C/done
