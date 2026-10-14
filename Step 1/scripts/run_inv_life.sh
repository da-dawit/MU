#!/usr/bin/env bash
# The invulnerable control's life alone (S3's chain D), to run beside generation 0's life (OBS 5.136).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; INV=$R/cw_life5_inv
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
BODY='{"delta0": 0.001, "k_m": 0.000665, "k_t": 0.0001, "phi_comfort": 1.67, "phi_ref": 1.67, "k_w": 0.0008}'
BT='{"pushing": {"k_f": 0.00335}, "picking": {"k_f": 0.0676}}'
[ -f $INV/mind4.pt ] && exit 0
log "the invulnerable control's life started beside generation 0's"
$PY scripts/cw_life5.py --tasks pushing,picking --out $INV --caregiver answer --body "$BODY" --body_task "$BT" \
    --invulnerable --mind_pushing "$B" --mind_picking "$MK" > $R/cw_life5_inv_stdout.txt 2>&1 && mark inv_life \
  || log "inv life FAILED"
