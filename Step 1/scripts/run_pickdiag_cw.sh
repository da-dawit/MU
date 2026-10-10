#!/usr/bin/env bash
# Picking handover diagnosis (OBS 5.105, K4) on one life's model (OBS 5.109), side by side with living MU: CausalWorld's
# grasp reflex lifts, MU takes over three steps into the rise and acts as the life's picking mind.
#   bash scripts/run_pickdiag_cw.sh            (on the box, from "Step 1", once cw_stage_ALL.done exists)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=/venv/main/bin/python
R=results
while [ ! -f $R/cw_stage_ALL.done ]; do sleep 20; done
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
$PY scripts/cw_pick_diag.py --model $R/cw_life/model.pt --n 64 --careful 3 --reflex 0.1 --mind "$MK" \
    --out $R/cw_life/pick_diag.json > $R/cw_life_pick_diag.txt 2>&1 && touch $R/cw_stage_pickdiag.done
