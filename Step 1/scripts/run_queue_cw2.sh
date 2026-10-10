#!/usr/bin/env bash
# The next box (OBS 5.109): levers first (about 40 min), an automatic choice, then ONE life learning pushing and
# picking together, then both tasks' protocols at 100 episodes. Stage markers only on success; ALL at the end.
#   bash scripts/run_queue_cw2.sh            (on the box, from "Step 1"; started by scripts/launch_cw2.sh)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=/venv/main/bin/python
R=results; mkdir -p $R
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue2.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }

[ -x /tmp/cw38/bin/python ] || bash scripts/check_causalworld.sh > $R/cw_setup.log 2>&1
/tmp/cw38/bin/python -c "import causal_world" || { log "CausalWorld setup FAILED"; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/cw_setup.log 2>&1
mark setup

# 1. one life, two tasks (256 learning simulators each), a final consolidation, then pushing's acting chosen on its
#    tracking worlds (never the test seeds) among four candidates: the base; + turning at the goal; + grip; + the adaptive
#    wall grasp. Imagination uses 3 of the 5 members (k_plan) throughout, about 40% cheaper.
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
R1='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3, "rot_near": 0.03, "w_rot_near": 1.0}'
G1='{"synergy": "grip", "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3, "rot_near": 0.03, "w_rot_near": 1.0}'
G2='{"synergy": "grip", "H": 24, "N": 400, "aim": "adaptive", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3, "rot_near": 0.03, "w_rot_near": 1.0}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
$PY scripts/cw_life.py --tasks pushing,picking --out $R/cw_life --workers 256 --practice 6 --track_every 3 --final_epochs 30 \
    --final 0 --mind_pushing "$B" --choose_pushing "[$B, $R1, $G1, $G2]" --mind_picking "$MK" > $R/cw_life_stdout.txt 2>&1 \
    && mark life || { log "life FAILED"; mark ALL; exit 1; }

# 2. both tasks' protocols at the same time (100 episodes each)
$PY scripts/cw_life.py --tasks pushing --model $R/cw_life/model.pt --choice $R/cw_life/choice.json --out $R/cw_life \
    --final 100 --mind_pushing "$B" > $R/cw_life_test_pushing.txt 2>&1 && mark test_pushing &
$PY scripts/cw_life.py --tasks picking --model $R/cw_life/model.pt --out $R/cw_life --final 100 --mind_picking "$MK" \
    > $R/cw_life_test_picking.txt 2>&1 && mark test_picking &
wait
mark ALL
