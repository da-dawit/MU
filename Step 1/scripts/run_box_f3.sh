#!/usr/bin/env bash
# OBS 5.267 on box F, from "Step 1": the slow-slide reflex (OBS 5.266) on OBS 5.233's learned-grip children (PL,
# results/cw5_gut2/lives/PL_s*), both arms on this machine: PL_far (ADR-E80's body, MU_GRIP_PARTS=2, --H 150; tag PLFB,
# results/cw5_pl_far_b) and PL_slide (the same and MU_GRIP_SLIDE=1; tag PLSL, results/cw5_pl_slide).
# Env: CWPY, CHAINS (tests at once per arm, default 5), NO_WB=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxf3; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
OUTS="results/cw5_pl_far_b results/cw5_pl_slide"; mkdir -p $OUTS
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxf3 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxf3 --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
BODY="MU_GRIP_PARTS=2 MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1"
CH=${CHAINS:-5}
log "started: PL_far and PL_slide"
( CWPY=$CWPY TURN=0 GDIR=results/cw5_gut2 LIFE=PL ARM_ENV="$BODY" TEST_ARGS="--H 150" TAG=PLFB OUTD=cw5_pl_far_b \
    CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "PL_far done" ) &
( CWPY=$CWPY TURN=0 GDIR=results/cw5_gut2 LIFE=PL ARM_ENV="$BODY MU_GRIP_SLIDE=1" TEST_ARGS="--H 150" TAG=PLSL \
    OUTD=cw5_pl_slide CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "PL_slide done" ) &
wait
log "all done"; touch $C/done
