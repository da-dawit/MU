#!/usr/bin/env bash
# OBS 5.281's gate WG on box F, from "Step 1": each life's practised memory (MEM/lives/P_s*, default OBS 5.279's
# results/cw5_practice_v2) tested on the development worlds of all four tasks with its grasp world model (tag WGG,
# results/cw5_wg_g) and with its replay one (tag WGR, results/cw5_wg_r): the same body (ADR-E84's), hand, memory, gut
# and --H 150; only the world model differs. Waits for every life's two models (run_box_gp.sh, run_box_gp5.sh) and for
# run_box_p2.sh's tests to end, so the two runs never share the box. Touches results/cw5_wg/done.
# Env: CWPY, CHAINS (tests at once per arm, default 5), MEM, SEEDS (default "0 1 2 3 4").
set -u
cd "$(dirname "$0")/.."
CWPY=${CWPY:-/tmp/cw38/bin/python}; G=results/cw5_grasp; MEM=${MEM:-results/cw5_practice_v2}; O=results/cw5_wg
SEEDS=${SEEDS:-"0 1 2 3 4"}; mkdir -p $O/logs
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 MU_LIFT_GUIDE=1"
log() { echo "$(date -u +%H:%M:%S) $*" >> $O/logs/queue.log; }
ready() {
  for s in $SEEDS; do
    for m in replay grasp; do grep -qh "^[0-9:]* ${m}_model_s$s done" $G/logs/queue.log $G/logs/queue5.log 2>/dev/null || return 1; done
  done
  [ -f results/boxp2/done ]
}
log "waiting for every life's models and for run_box_p2.sh's tests"
until ready; do sleep 60; done
for arm in grasp replay; do
  D=$O/$arm; mkdir -p $D/lives $D/models
  for s in $SEEDS; do
    ln -sfn "$(pwd)/$MEM/lives/P_s$s" $D/lives/P_s$s; mkdir -p $D/models/s$s
    ln -sfn "$(pwd)/$G/models/${arm}_s$s/objworld.pt" $D/models/s$s/objworld.pt
    ln -sfn "$(pwd)/results/cw5_gut/models/s$s/hand.pt" $D/models/s$s/hand.pt
  done
done
log "started: WGG (grasp) and WGR (replay), memory $MEM"
( CWPY=$CWPY TURN=0 GDIR=$O/grasp LIFE=P ARM_ENV="$BODY" TEST_ARGS="--H 150" SEEDS="$SEEDS" \
    TASKS="picking pushing pick_and_place stacking2" TAG=WGG OUTD=cw5_wg_g CHAINS=${CHAINS:-5} bash scripts/run_cw_turn_test.sh
  log "WGG done" ) &
sleep 60
( CWPY=$CWPY TURN=0 GDIR=$O/replay LIFE=P ARM_ENV="$BODY" TEST_ARGS="--H 150" SEEDS="$SEEDS" \
    TASKS="picking pushing pick_and_place stacking2" TAG=WGR OUTD=cw5_wg_r CHAINS=${CHAINS:-5} bash scripts/run_cw_turn_test.sh
  log "WGR done" ) &
wait
log "all done"; touch $O/done
