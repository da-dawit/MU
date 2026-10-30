#!/usr/bin/env bash
# OBS 5.249 on one box, from "Step 1" (launch_box_e.sh stages and starts it): the declared CausalWorld headline with
# grips MU learned itself, on the lockbox's worlds 250-299 (never touched), 50 worlds a protocol, five lives, pushing and
# picking: PL_ease (OBS 5.233's learned-grip children, MU_GRIP_PARTS=2, with ADR-E77's body; tag PLEL,
# results/cw5_lock_pl_ease) and, for the pairing, P_ease (the designed clip with the same body; tag PEL2,
# results/cw5_lock_ease2). Env: CWPY, CHAINS (tests at once per arm, default 5), NO_WB=1 (no W&B stream).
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
OUTS="results/cw5_lock_pl_ease results/cw5_lock_ease2"; mkdir -p $OUTS
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxe " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxe --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25"; CH=${CHAINS:-5}
( CWPY=$CWPY TURN=0 GDIR=results/cw5_gut2 LIFE=PL ARM_ENV="CW_LOCK_FROM=250 MU_GRIP_PARTS=2 $BODY" TEST_ARGS="--lockbox" \
    FINAL=50 TAG=PLEL OUTD=cw5_lock_pl_ease CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "PL_ease's lockbox done" ) &
( CWPY=$CWPY TURN=0 ARM_ENV="CW_LOCK_FROM=250 $BODY" TEST_ARGS="--lockbox" FINAL=50 TAG=PEL2 OUTD=cw5_lock_ease2 CHAINS=$CH \
    bash scripts/run_cw_turn_test.sh; log "P_ease's lockbox done" ) &
wait
log "all done"; touch $C/done
