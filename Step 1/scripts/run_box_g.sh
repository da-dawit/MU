#!/usr/bin/env bash
# The next box's queue, from "Step 1", most important first, so what the credit reaches is what matters most:
#   A (OBS 5.289) RSV2: PV2's lives with MU_REACH_SOLID=1, all four tasks, development worlds, five lives;
#   B (OBS 5.290) deliberate practice with true plans and felt outcomes, five lives, beside A (little GPU);
#   C (OBS 5.291) one designed rule off at a time, first 10 worlds a protocol, after A and B.
# Touches results/boxg/done. Env: CWPY, CHAINS (default 5), PAR (lives at once in B, default 3), NO_ABLATE=1, NO_WB=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; export CW_PY=$CWPY
C=results/boxg; F=results/cw5_felt; mkdir -p $C/logs $F/probe $F/logs results/cw5_rs results/cw5_ablate
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 MU_LIFT_GUIDE=1"
TASKS4="picking pushing pick_and_place stacking2"; CH=${CHAINS:-5}; PAR=${PAR:-3}
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxg " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxg --until $C/done $C/logs results/cw5_rs results/cw5_ablate $F > $C/logs/wb_stream.txt 2>&1 & )
for c in check_cw_reach check_cw_judge check_cw_lift; do
  if ! $PY scripts/$c.py > $C/logs/$c.txt 2>&1; then log "$c FAILED: nothing started"; touch $C/done; exit 1; fi
done
log "started: A (RSV2), B (recorded practice), then C"
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice_v2 LIFE=P ARM_ENV="$BODY MU_REACH_SOLID=1" TEST_ARGS="--H 150" TASKS="$TASKS4" \
    TAG=RSV2 OUTD=cw5_rs CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "A done" ) &
felt() {
  local s=$1 M=results/cw5_gut/models/s$1
  if env $BODY $PY scripts/probe_cw_choice.py --life_dir results/cw5_practice_v2/lives/P_s$s --life $s --hand $M/hand.pt \
       --see_model $M/objworld.pt --out $F/probe --groups 4 --k 16 --batches 24 --seed0 2009850 --scene \
       --tasks picking,pick_and_place,stacking2,pushing --tag _felt_s$s > $F/logs/felt_s$s.txt 2>&1; then log "felt s$s done"; else log "felt s$s FAILED"; fi
}
running=0
for s in 0 1 2 3 4; do
  felt $s & running=$((running + 1)); sleep 20
  if [ $running -ge $PAR ]; then wait -n; running=$((running - 1)); fi
done
wait
log "A and B done"
if [ "${NO_ABLATE:-0}" != 1 ]; then
  for arm in "NOGUIDE MU_LIFT_GUIDE=0" "NOPLACE MU_PLACE=0" "NONUDGE MU_NUDGE=0" "NOREFLEX MU_GRIP_REFLEX=0" "NOEASE MU_GRIP_EASE=0" "NOEFFORT MU_EFFORT=0" "NOMEM MU_GRIP_MEMORY=0"; do
    tag=${arm%% *}; off=${arm#* }
    CWPY=$CWPY TURN=0 GDIR=results/cw5_practice_v2 LIFE=P ARM_ENV="$BODY $off" TEST_ARGS="--H 150" FINAL=10 TASKS="$TASKS4" \
      TAG=$tag OUTD=cw5_ablate/$tag CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "$tag done"
  done
fi
log "all done"; touch $C/done
