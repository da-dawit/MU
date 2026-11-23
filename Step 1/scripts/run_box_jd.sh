#!/usr/bin/env bash
# OBS 5.284's test on box F, from "Step 1": PV2's lives (results/cw5_practice_v2/lives/P_s*) tested on the development
# worlds of all four tasks with the felt judge choosing the grip (MU_JUDGE=auto: each life's deliberate practice, 96
# worlds a task; life 0's the first 96 of choice_scene_s0.json), the original models (tag JDV2, results/cw5_jd_tests).
# The comparison is PV2 itself. Waits for the deliberate practice of every life (run_box_dp.sh) and for GIV2
# (run_box_gi.sh) to end. Touches results/cw5_jd/done. Env: CWPY, SEEDS (default "0 1 2 3 4"), CHAINS (default 5).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; export CW_PY=$CWPY
G=results/cw5_grasp; O=results/cw5_jd; mkdir -p $O/logs $O/lives $O/models; SEEDS=${SEEDS:-"0 1 2 3 4"}
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 MU_LIFT_GUIDE=1"
log() { echo "$(date -u +%H:%M:%S) $*" >> $O/logs/queue.log; }
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name cw5_jd " > /dev/null || \
  ( $PY scripts/wb_stream.py --name cw5_jd --until $O/done $O results/cw5_jd_tests > $O/logs/wb_stream.txt 2>&1 & )
tries() { [ "$1" = 0 ] && echo $G/probe/choice_scene_s0.json || echo $G/probe/choice_dp_s$1.json; }
ready() {
  [ -f results/cw5_gi/done ] && [ -f $G/logs/done_dp ] || return 1
  for s in $SEEDS; do [ -f "$(tries $s)" ] || return 1; done
}
log "waiting for every life's deliberate practice and for GIV2 (OBS 5.284)"
until ready; do sleep 60; done
for s in $SEEDS; do
  ln -sfn "$(pwd)/results/cw5_practice_v2/lives/P_s$s" $O/lives/P_s$s; mkdir -p $O/models/s$s
  ln -sfn "$(pwd)/results/cw5_gut/models/s$s/objworld.pt" $O/models/s$s/objworld.pt
  ln -sfn "$(pwd)/results/cw5_gut/models/s$s/hand.pt" $O/models/s$s/hand.pt
  ln -sfn "$(pwd)/$(tries $s)" $O/models/s$s/judge.json
done
log "every judge ready; JDV2 started"
CWPY=$CWPY TURN=0 GDIR=$O LIFE=P ARM_ENV="$BODY MU_JUDGE=auto MU_JUDGE_WORLDS=96" TEST_ARGS="--H 150" SEEDS="$SEEDS" \
  TASKS="picking pushing pick_and_place stacking2" TAG=JDV2 OUTD=cw5_jd_tests CHAINS=${CHAINS:-5} bash scripts/run_cw_turn_test.sh
log "all done"; touch $O/done
