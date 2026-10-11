#!/usr/bin/env bash
# ADR-E53 stage S1 (math/17 §6): MU v4 on the real simulators. A smoke life first (8 robots, short episodes: does every
# part run against CausalWorld: senses, the guided hand, mid-episode shifts, deaths and rebirths?), then the calibration
# life at MU v2.4's default mental acts, which reports the body constants that meet math/17 §1's targets.
#   bash scripts/run_queue_cw5_s1.sh            (on the box, from "Step 1"; started by scripts/launch_cw5.sh)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=/venv/main/bin/python
R=results; mkdir -p $R
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
[ -x /tmp/cw38/bin/python ] || bash scripts/check_causalworld.sh > $R/cw_setup.log 2>&1
/tmp/cw38/bin/python -c "import causal_world" || { log "CausalWorld setup FAILED"; mark S1; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/cw_setup.log 2>&1
nproc >> $R/cw_setup.log; lscpu | grep -E "Model name|MHz" >> $R/cw_setup.log   # the host CPU matters (OBS 5.110)
mark setup
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
$PY scripts/cw_life5.py --smoke --tasks pushing,picking --out $R/cw_life5_smoke --mind_pushing "$B" --mind_picking "$MK" \
    > $R/cw_life5_smoke_stdout.txt 2>&1 && mark smoke || { log "smoke FAILED"; mark S1; exit 1; }
$PY scripts/cw_life5.py --fixed --calibrate --tasks pushing,picking --out $R/cw_life5_calib --explore 1 --play 1 \
    --practice 2 --final_epochs 0 --mind_pushing "$B" --mind_picking "$MK" > $R/cw_life5_calib_stdout.txt 2>&1 \
    && mark calib || log "calibration FAILED"
mark S1
