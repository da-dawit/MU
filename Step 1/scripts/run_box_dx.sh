#!/usr/bin/env bash
# OBS 5.271 (diagnosis, recorded only) and 5.272 (measured as pre-registered) on box F, from "Step 1":
#   (1) the body alone holding heavy blocks (probe_cw_hold.py: fixed grips, masses 20-100 g; results/cw5_probe_hold);
#   (2) what the declared configuration (P_practised: results/cw5_practice, ADR-E80's body, --H 150) does where it
#       fails: GIFs and every step logged, lives 0 and 3, picking P1 P2 P4 P7 P8 and pushing P9 P10 P11, 6 worlds each
#       (results/gifs_dx, results/cw5_dx_<task>);
#   (3) the other two CausalWorld tasks measured again, pick_and_place and stacking2, development worlds, five lives:
#       P_far (tag XPF, results/cw5_other_far) and P_practised (tag XPR, results/cw5_other_practised).
# Env: CWPY, CHAINS (tests at once per arm in (3), default 5), NO_WB=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxdx; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
OUTS="results/cw5_probe_hold results/gifs_dx results/cw5_dx_picking results/cw5_dx_pushing results/cw5_other_far results/cw5_other_practised"
mkdir -p $OUTS
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxdx " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxdx --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1"
CH=${CHAINS:-5}
log "started: the hold probe, the failure GIFs, and pick_and_place / stacking2 measured again"
( env $BODY CW_PY=$CWPY $PY scripts/probe_cw_hold.py --hand results/cw5_gut/models/s0/hand.pt --out results/cw5_probe_hold \
    > $C/logs/probe_hold.txt 2>&1 && log "hold probe done" || log "hold probe FAILED" ) &
GIFENV="$BODY CW_GIF_DIR=results/gifs_dx/PDX CW_GIF_EVERY=3 CW_STEP_LOG=2"
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice LIFE=P ARM_ENV="$GIFENV" TEST_ARGS="--H 150 --protocols P1,P2,P4,P7,P8" \
    FINAL=6 TASKS=picking SEEDS="0 3" TAG=PDX OUTD=cw5_dx_picking CHAINS=2 bash scripts/run_cw_turn_test.sh
  log "failure GIFs (picking) done" ) &
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice LIFE=P ARM_ENV="$GIFENV" TEST_ARGS="--H 150 --protocols P9,P10,P11" \
    FINAL=6 TASKS=pushing SEEDS="0 3" TAG=PDX OUTD=cw5_dx_pushing CHAINS=2 bash scripts/run_cw_turn_test.sh
  log "failure GIFs (pushing) done" ) &
( CWPY=$CWPY TURN=0 ARM_ENV="$BODY" TEST_ARGS="--H 150" TASKS="pick_and_place stacking2" TAG=XPF OUTD=cw5_other_far \
    CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "pick_and_place, stacking2: P_far done" ) &
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice LIFE=P ARM_ENV="$BODY" TEST_ARGS="--H 150" TASKS="pick_and_place stacking2" \
    TAG=XPR OUTD=cw5_other_practised CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "pick_and_place, stacking2: P_practised done" ) &
wait
log "all done"; touch $C/done
