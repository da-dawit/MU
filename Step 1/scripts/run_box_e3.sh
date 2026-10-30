#!/usr/bin/env bash
# OBS 5.253 on box E, from "Step 1": the designed-clip children P with ADR-E77's body and MU_GRIP_RECRUIT=1 on the
# development worlds, pushing and picking, five lives (tag PRC, results/cw5_recruit), paired with run_box_e2.sh's P_ease
# (PEE) on this machine; and picking's steps logged for lives 0 and 2 (tag PRCX, results/cw5_recruit_rich).
# Env: CWPY, CHAINS (tests at once, default 5), NO_WB=1 (no W&B stream).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxe3; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
OUTS="results/cw5_recruit results/cw5_recruit_rich"; mkdir -p $OUTS
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxe3 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxe3 --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
ARM="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_GRIP_RECRUIT=1"
log "started: P_recruit ($ARM)"
( CWPY=$CWPY TURN=0 ARM_ENV="$ARM" TAG=PRC OUTD=cw5_recruit CHAINS=${CHAINS:-5} bash scripts/run_cw_turn_test.sh; log "P_recruit done" ) &
( CWPY=$CWPY TURN=0 ARM_ENV="$ARM CW_STEP_LOG=2" TASKS=picking SEEDS="0 2" TAG=PRCX OUTD=cw5_recruit_rich CHAINS=2 \
    bash scripts/run_cw_turn_test.sh; log "P_recruit's step log done" ) &
wait
log "all done"; touch $C/done
