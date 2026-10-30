#!/usr/bin/env bash
# OBS 5.249 and 5.250 on one box, from "Step 1" (launch_box_e.sh stages and starts it), all with ADR-E77's body:
#   (1) OBS 5.249, the declared headline with grips MU learned itself, on the lockbox's worlds 250-299 (never touched),
#       50 worlds a protocol, five lives, pushing and picking: PL_ease (OBS 5.233's learned-grip children,
#       MU_GRIP_PARTS=2; tag PLEL, results/cw5_lock_pl_ease) and, for the pairing, P_ease (tag PEL2, results/cw5_lock_ease2);
#   (2) OBS 5.250, why lives differ (development worlds): lives 2-4 with life 0's world and hand models (tag PSW0,
#       results/cw5_swap0), lives 0-1 with life 2's (tag PSW2, results/cw5_swap2), each with its own memory and gut;
#       and picking's steps logged with the chosen grips for all five lives (tag PGX, results/cw5_grip_rich).
# Env: CWPY, CHAINS (tests at once per arm, default 5), NO_WB=1 (no W&B stream).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxe; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
[ -x "$CWPY" ] || bash scripts/check_causalworld.sh > $C/logs/cw_setup.log 2>&1        # CausalWorld's own Python 3.8
$CWPY -c "import causal_world" >> $C/logs/cw_setup.log 2>&1 || log "CausalWorld setup FAILED"
$PY -c "import wandb, yaml" 2>/dev/null || $PY -m pip install -q wandb pyyaml >> $C/logs/cw_setup.log 2>&1
log "setup done"
OUTS="results/cw5_lock_pl_ease results/cw5_lock_ease2 results/cw5_swap0 results/cw5_swap2 results/cw5_grip_rich"; mkdir -p $OUTS
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxe " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxe --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25"; CH=${CHAINS:-5}
( CWPY=$CWPY TURN=0 GDIR=results/cw5_gut2 LIFE=PL ARM_ENV="CW_LOCK_FROM=250 MU_GRIP_PARTS=2 $BODY" TEST_ARGS="--lockbox" \
    FINAL=50 TAG=PLEL OUTD=cw5_lock_pl_ease CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "PL_ease's lockbox done" ) &
( CWPY=$CWPY TURN=0 ARM_ENV="CW_LOCK_FROM=250 $BODY" TEST_ARGS="--lockbox" FINAL=50 TAG=PEL2 OUTD=cw5_lock_ease2 CHAINS=$CH \
    bash scripts/run_cw_turn_test.sh; log "P_ease's lockbox done" ) &
( CWPY=$CWPY TURN=0 ARM_ENV="$BODY" MSEED=0 SEEDS="2 3 4" TAG=PSW0 OUTD=cw5_swap0 CHAINS=3 bash scripts/run_cw_turn_test.sh
  log "lives 2-4 with life 0's models done" ) &
( CWPY=$CWPY TURN=0 ARM_ENV="$BODY" MSEED=2 SEEDS="0 1" TAG=PSW2 OUTD=cw5_swap2 CHAINS=2 bash scripts/run_cw_turn_test.sh
  log "lives 0-1 with life 2's models done" ) &
( CWPY=$CWPY TURN=0 ARM_ENV="$BODY CW_STEP_LOG=2" TASKS=picking TAG=PGX OUTD=cw5_grip_rich CHAINS=5 \
    bash scripts/run_cw_turn_test.sh; log "picking's steps with the grips done" ) &
wait
log "all done"; touch $C/done
