#!/usr/bin/env bash
# Beside life v3's tests (OBS 5.114): steady plans for a model that now knows the grip. Picking on the 64 development
# worlds with white noise and colored noise (beta 2.5, 3.0), and the handover with beta 2.5.
#   bash scripts/run_life4_extra.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=/venv/main/bin/python
R=results; L=$R/cw_life4
while [ ! -f $R/cw_stage_life4.done ] && [ ! -f $R/cw_stage_LIFE4.done ]; do sleep 20; done
[ -f $L/model.pt ] || exit 1
V='[{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}, {"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3, "beta": 2.5}, {"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3, "beta": 3.0}]'
MKB='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3, "beta": 2.5}'
$PY scripts/cw_tune.py --model $L/model.pt --task picking --variants "$V" --out $L/tune_beta_picking.json > $L/tune_beta_picking.txt 2>&1 &
$PY scripts/cw_pick_diag.py --model $L/model.pt --n 64 --careful 3 --reflex 0.1 --mind "$MKB" --out $L/pick_diag_beta.json > $L/pick_diag_beta.txt 2>&1 &
wait
touch $R/cw_stage_life4_extra.done
