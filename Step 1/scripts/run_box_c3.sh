#!/usr/bin/env bash
# OBS 5.246 on box C, from "Step 1": the designed-clip children P (results/cw5_gut/lives/P_s*) with MU_GRIP_EASE=1 and
# OBS 5.244's best combination (reflexes and the growing push) on the development worlds, pushing and picking (tag PE,
# results/cw5_ease), and their picking steps logged with the hand and the plan for lives 0-1 (tag PEX,
# results/cw5_ease_rich). Paired later with P_reflex_nudge (results/cw5_reflex_nudge). Env: CWPY, CHAINS (default 5),
# NO_WB=1 (no W&B stream).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxc3; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
OUTS="results/cw5_ease results/cw5_ease_rich"; mkdir -p $OUTS
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxc3 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxc3 --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
ARM="MU_GRIP_EASE=1 MU_GRIP_REFLEX=1 MU_PLACE=1 MU_NUDGE=0.25"
log "started: P_ease ($ARM)"
( CWPY=$CWPY TURN=0 ARM_ENV="$ARM" TAG=PE OUTD=cw5_ease CHAINS=${CHAINS:-5} bash scripts/run_cw_turn_test.sh
  log "P_ease done" ) &
( CWPY=$CWPY TURN=0 ARM_ENV="$ARM CW_STEP_LOG=2" TASKS=picking SEEDS="0 1" TAG=PEX OUTD=cw5_ease_rich CHAINS=2 \
    bash scripts/run_cw_turn_test.sh; log "P_ease's step log done" ) &
wait
log "all done"; touch $C/done
