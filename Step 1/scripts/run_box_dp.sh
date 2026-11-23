#!/usr/bin/env bash
# ADR-E87's deliberate practice on box F, from "Step 1": each life's practised mind (results/cw5_practice_v2/lives/P_s*)
# tries its own 16 candidates in 16 copies of each of 96 training worlds a task (P10/P10d, space A; seeds
# 2,009,550 + 10,000 x life + ..., the life's own play block), every try carried out by its body and felt: the judge's
# experience (probe_cw_choice.py --scene, no model scored). LIFES (default "1 2 3 4"), PAR at once (default 2).
# Touches results/cw5_grasp/logs/done_dp.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; export CW_PY=$CWPY
G=results/cw5_grasp; C=$G/logs; LIFES=${LIFES:-"1 2 3 4"}; PAR=${PAR:-2}
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 MU_LIFT_GUIDE=1"
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/queue_dp.log; }
one() {
  local s=$1 M=results/cw5_gut/models/s$1
  log "deliberate practice, life $s, started"
  if env $BODY $PY scripts/probe_cw_choice.py --life_dir results/cw5_practice_v2/lives/P_s$s --life $s --hand $M/hand.pt \
       --see_model $M/objworld.pt --out $G/probe --groups 4 --k 16 --batches 24 --seed0 2009550 --scene \
       --tasks picking,pick_and_place,stacking2,pushing --tag _dp_s$s > $C/dp_s$s.txt 2>&1; then log "deliberate practice, life $s, done"
  else log "deliberate practice, life $s, FAILED"; fi
}
log "started: lives $LIFES, $PAR at once (ADR-E87)"
running=0
for s in $LIFES; do
  one $s & running=$((running + 1)); sleep 30
  if [ $running -ge $PAR ]; then wait -n; running=$((running - 1)); fi
done
wait
log "all done"; touch $C/done_dp
