#!/usr/bin/env bash
# OBS 5.147: pick_and_place zero-shot, seen as picking (the first 56 numbers; the wall unseen), with generation 0's
# picking mind and body: emotion and fixed, P0-P11, 50 episodes, in free slots (at most four heavy processes).
#   bash scripts/run_queue_cw5_pnp.sh            (on the box, from "Step 1")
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
log "pnp: pick_and_place zero-shot (emotion, fixed)"
tp() { $PY scripts/cw_test5.py --life $L --task pick_and_place --mind "$MK" --final 50 "$@"; }
slot; ( tp --arms emotion --tag _emotion > $L/t_pnp_emotion.txt 2>&1 && mark pnp_emotion ) &
slot; ( tp --arms fixed --tag _fixed > $L/t_pnp_fixed.txt 2>&1 && mark pnp_fixed ) &
wait
mark pnp
