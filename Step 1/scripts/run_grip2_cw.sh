#!/usr/bin/env bash
# MU plays with its own grip, consolidates, and is checked (OBS 5.113), second try: episodes whose cube left the arena
# dropped and a fine-tuning learning rate (the first consolidation diverged):
#   1. grip play: 256 picking worlds x 2 rounds (cw_grip_play.py);
#   2. consolidation of the life's model on the life's experience + the play (cw_consolidate.py, 12 epochs);
#   3. side by side: the plan-grid probe, picking on the 64 development worlds, the handover, and pushing on its 64
#      development worlds (is pushing unharmed?).
#   bash scripts/run_grip_cw.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=/venv/main/bin/python
R=results
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue3.log; }
log "grip consolidation v2 started"

$PY scripts/cw_consolidate.py --model $R/cw_life/model.pt --exp $R/cw_life/experience.npz $R/cw_grip_play/play.npz \
    --out $R/cw_life_grip2 > $R/cw_life_grip2_stdout.txt 2>&1 || { log "consolidation FAILED"; exit 1; }
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
B=$($PY -c 'import json;print(json.dumps(json.load(open("results/cw_life/choice.json"))["pushing"]))')
G=$R/cw_life_grip2
$PY scripts/cw_pick_probe.py --model $G/model.pt --out $G/pick_probe.json > $G/pick_probe.txt 2>&1 &
$PY scripts/cw_tune.py --model $G/model.pt --task picking --variants "[$MK]" --out $G/tune_picking.json > $G/tune_picking.txt 2>&1 &
$PY scripts/cw_pick_diag.py --model $G/model.pt --n 64 --careful 3 --reflex 0.1 --mind "$MK" --out $G/pick_diag.json > $G/pick_diag.txt 2>&1 &
$PY scripts/cw_tune.py --model $G/model.pt --task pushing --variants "[$B]" --out $G/tune_pushing.json > $G/tune_pushing.txt 2>&1 &
wait
touch $R/cw_stage_GRIP2.done; log "stage GRIP2 done"
