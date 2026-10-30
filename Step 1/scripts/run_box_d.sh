#!/usr/bin/env bash
# OBS 5.244 on one box, from "Step 1" (launch_box_d.sh stages and starts it): CausalWorld's development worlds, five
# lives, each arm paired later with the lives' own tests:
#   P_reflex (MU_GRIP_REFLEX=1; tag PR, results/cw5_reflex), its picking steps logged for lives 0-1 (tag PRD,
#   results/cw5_reflex_diag); P_reflex_nudge (with MU_PLACE=1 MU_NUDGE=0.25; tag PRN, results/cw5_reflex_nudge);
#   PL_nudge (OBS 5.233's learned-grip children, MU_GRIP_PARTS=2, with the growing push; tag PLN, results/cw5_pl_nudge).
# Env: PY, CWPY, CHAINS (tests at once per arm, default 4), NO_WB=1 (no W&B stream).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxd; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
[ -x "$CWPY" ] || bash scripts/check_causalworld.sh > $C/logs/cw_setup.log 2>&1        # CausalWorld's own Python 3.8
$CWPY -c "import causal_world" >> $C/logs/cw_setup.log 2>&1 || log "CausalWorld setup FAILED"
log "setup done"
OUTS="results/cw5_reflex results/cw5_reflex_diag results/cw5_reflex_nudge results/cw5_pl_nudge"; mkdir -p $OUTS
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxd " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxd --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
CH=${CHAINS:-4}
( CWPY=$CWPY TURN=0 ARM_ENV="MU_GRIP_REFLEX=1" TAG=PR OUTD=cw5_reflex CHAINS=$CH bash scripts/run_cw_turn_test.sh
  log "P_reflex done" ) &
( CWPY=$CWPY TURN=0 ARM_ENV="MU_GRIP_REFLEX=1 CW_STEP_LOG=1" TASKS=picking SEEDS="0 1" TAG=PRD OUTD=cw5_reflex_diag \
    CHAINS=2 bash scripts/run_cw_turn_test.sh; log "P_reflex's step log done" ) &
( CWPY=$CWPY TURN=0 ARM_ENV="MU_GRIP_REFLEX=1 MU_PLACE=1 MU_NUDGE=0.25" TAG=PRN OUTD=cw5_reflex_nudge CHAINS=$CH \
    bash scripts/run_cw_turn_test.sh; log "P_reflex_nudge done" ) &
( CWPY=$CWPY TURN=0 GDIR=results/cw5_gut2 LIFE=PL ARM_ENV="MU_GRIP_PARTS=2 MU_PLACE=1 MU_NUDGE=0.25" TAG=PLN \
    OUTD=cw5_pl_nudge CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "PL_nudge done" ) &
wait
log "all done"; touch $C/done
