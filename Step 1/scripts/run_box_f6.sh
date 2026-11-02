#!/usr/bin/env bash
# OBS 5.270's declared measurement on box F, from "Step 1": the lockbox's worlds 350-399 (CW_LOCK_FROM=350, never
# touched), 50 worlds a protocol, pushing and picking, five lives, both arms on this machine: P_practised (tag LPR: the
# practised memory in $PDIR, ADR-E81) and P_far (tag LPF: each life's own memory), ADR-E80's body with --H 150.
# Env: PDIR (the practised lives' results dir, default results/cw5_practice), CWPY, CHAINS (tests at once per arm,
# default 5), NO_WB=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxf6; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
OUTS="results/cw5_lock_practised results/cw5_lock_far_b"; mkdir -p $OUTS
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxf6 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxf6 --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 CW_LOCK_FROM=350"
PDIR=${PDIR:-results/cw5_practice}; CH=${CHAINS:-5}
log "declared: P_practised ($PDIR) and P_far on the lockbox's worlds 350-399"
( CWPY=$CWPY TURN=0 GDIR=$PDIR LIFE=P ARM_ENV="$BODY" TEST_ARGS="--H 150 --lockbox" FINAL=50 TAG=LPR \
    OUTD=cw5_lock_practised CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "P_practised (lockbox) done" ) &
( CWPY=$CWPY TURN=0 ARM_ENV="$BODY" TEST_ARGS="--H 150 --lockbox" FINAL=50 TAG=LPF OUTD=cw5_lock_far_b CHAINS=$CH \
    bash scripts/run_cw_turn_test.sh; log "P_far (lockbox) done" ) &
wait
log "all done"; touch $C/done
