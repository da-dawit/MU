#!/usr/bin/env bash
# OBS 5.252 on box E, from "Step 1": the designed-clip children P with ADR-E77's body on the development worlds,
# pushing and picking, five lives, both arms on this one machine: P_ease again (tag PEE, results/cw5_ease_e) and P_lend
# (MU_LEND_FLOOR=0: a squeeze recalled from the stories is no floor; tag PLF, results/cw5_lend).
# Env: CWPY, CHAINS (tests at once per arm, default 5), NO_WB=1 (no W&B stream).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxe2; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
OUTS="results/cw5_ease_e results/cw5_lend"; mkdir -p $OUTS
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxe2 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxe2 --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25"; CH=${CHAINS:-5}
log "started: P_ease and P_lend ($BODY)"
( CWPY=$CWPY TURN=0 ARM_ENV="$BODY" TAG=PEE OUTD=cw5_ease_e CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "P_ease done" ) &
( CWPY=$CWPY TURN=0 ARM_ENV="$BODY MU_LEND_FLOOR=0" TAG=PLF OUTD=cw5_lend CHAINS=$CH bash scripts/run_cw_turn_test.sh
  log "P_lend done" ) &
wait
log "all done"; touch $C/done
