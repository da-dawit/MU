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

# 1. levers on the saved v2.3 model (uploaded to results/cw_v23/model.pt), familiar (A) and never-seen (B) worlds
B='"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0'
V="[{$B}, {$B, \"rot_near\": 0.03, \"w_rot_near\": 1.0}, {$B, \"rot_near\": 0.03, \"w_rot_near\": 2.0}, {$B, \"synergy\": \"grip\"}, {$B, \"k_plan\": 3}, {$B, \"N\": 256, \"iters\": 3, \"elite\": 26}, {$B, \"N\": 1000, \"iters\": 6, \"elite\": 100}]"
$PY scripts/cw_tune.py --model $R/cw_v23/model.pt --out $R/lever2_A.json --variants "$V" > $R/lever2_A.txt 2>&1 &
$PY scripts/cw_tune.py --protocol P11 --model $R/cw_v23/model.pt --out $R/lever2_B.json --variants "$V" > $R/lever2_B.txt 2>&1 &
wait
[ -f $R/lever2_A.json ] && [ -f $R/lever2_B.json ] && mark levers

# 2. the choice, made by the data on v2.3's model: the best turn setting; the cheaper planning if it costs < 0.02.
#    Grip and the adaptive wall grasp are chosen after the life has learned (its model has gripped; v2.3's never did).
$PY - > $R/choice.json <<'PYEOF'
import json
A = json.load(open("results/lever2_A.json")); B = json.load(open("results/lever2_B.json"))
score = lambda i: (A[i]["last"] + B[i]["last"]) / 2
base = score(0); mind = dict(A[0]["variant"])
best_rot = max([0, 1, 2], key=score)
if best_rot:
    mind.update({k: A[best_rot]["variant"][k] for k in ("rot_near", "w_rot_near")})
if score(4) >= base - 0.02:
    mind["k_plan"] = 3
cands = [mind, {**mind, "synergy": "grip"}, {**mind, "synergy": "grip", "aim": "adaptive"}]
pick = {"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": True, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0}
if "k_plan" in mind:
    pick["k_plan"] = 3
print(json.dumps({"pushing_candidates": cands, "picking": pick, "scores": [round(score(i), 3) for i in range(len(A))]}))
PYEOF
log "choice: $(cat $R/choice.json)"
CP=$($PY -c "import json; print(json.dumps(json.load(open('results/choice.json'))['pushing_candidates']))")
MP=$($PY -c "import json; print(json.dumps(json.load(open('results/choice.json'))['pushing_candidates'][0]))")
MK=$($PY -c "import json; print(json.dumps(json.load(open('results/choice.json'))['picking']))")

# 3. one life, two tasks (256 learning simulators each), a final consolidation, pushing's acting chosen on tracking
#    worlds among the candidates, then both tasks' protocols (100 episodes each)
$PY scripts/cw_life.py --tasks pushing,picking --out $R/cw_life --workers 256 --practice 8 --final_epochs 30 --final 100 \
    --mind_pushing "$MP" --choose_pushing "$CP" --mind_picking "$MK" > $R/cw_life_stdout.txt 2>&1 && mark life
mark ALL
