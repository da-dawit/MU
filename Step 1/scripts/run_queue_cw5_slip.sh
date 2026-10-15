#!/usr/bin/env bash
# OBS 5.147: the slip reflex in the handover test: hold_slip and free_slip on the same 64 worlds (P0, P10d; seeds
# 980,000+) as hold and free before (pick_diag5_P0.json, _P10d.json), so the arms are paired. One slot.
#   bash scripts/run_queue_cw5_slip.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env                    # W&B's key, set on the box only (never in the repo)
PY=/venv/main/bin/python
R=results; L=$R/cw_life5_g0s
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5|cw_pick_diag5)\.py'; }
slot() { sleep 45; while [ "$(heavy)" -ge 4 ]; do sleep 30; done; }     # at most four heavy processes (OBS 5.141)
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
log "slip: the slip reflex in the handover test (P0, P10d)"
slot
for pr in P0 P10d; do
  $PY scripts/cw_pick_diag5.py --life $L --mind "$MK" --arms hold_slip,free_slip --protocol $pr \
      --out $L/pick_diag5_slip_$pr.json > $L/pick_diag5_slip_$pr.txt 2>&1 || log "slip: $pr FAILED"
done
mark slip
