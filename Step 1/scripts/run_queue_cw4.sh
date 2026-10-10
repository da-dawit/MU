#!/usr/bin/env bash
# Life v3 (OBS 5.114): the two-task life of OBS 5.109/5.112 (acting as it chose: base v2.4, 3-member imagination), plus
# 2 rounds of grip play in picking worlds after babbling (the reflex grasps, MU plays with its own grip), the robust
# unrolled error, and the felt contexts saved with the model. Then both tasks' protocols at 100 episodes (paired with
# the 0.892 life), the picking handover and the plan-grid probe.
#   bash scripts/run_queue_cw4.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=/venv/main/bin/python
R=results
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue4.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
L=$R/cw_life4
log "life v3 (grip play) started"
$PY scripts/cw_life.py --tasks pushing,picking --out $L --workers 256 --practice 6 --track_every 3 --final_epochs 30 \
    --final 0 --grip_play 2 --mind_pushing "$B" --mind_picking "$MK" > $R/cw_life4_stdout.txt 2>&1 \
    && mark life4 || { log "life v3 FAILED"; mark LIFE4; exit 1; }
$PY scripts/cw_life.py --tasks pushing --model $L/model.pt --out $L --final 100 --mind_pushing "$B" > $L/test_pushing.txt 2>&1 && mark life4_push &
$PY scripts/cw_life.py --tasks picking --model $L/model.pt --out $L --final 100 --mind_picking "$MK" > $L/test_picking.txt 2>&1 && mark life4_pick &
$PY scripts/cw_pick_diag.py --model $L/model.pt --n 64 --careful 3 --reflex 0.1 --mind "$MK" --out $L/pick_diag.json > $L/pick_diag.txt 2>&1 &
$PY scripts/cw_pick_probe.py --model $L/model.pt --out $L/pick_probe.json > $L/pick_probe.txt 2>&1 &
wait
mark LIFE4
