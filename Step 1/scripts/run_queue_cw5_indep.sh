#!/usr/bin/env bash
# OBS 5.142: the arms that never read emotion's act values (the rule; fixed picking), run in the refit generation 0's
# folder while emotion's way of deciding is fixed. Three processes (the 16-robot diagnostic may still be running).
#   bash scripts/run_queue_cw5_indep.sh            (on the box, from "Step 1"; streamed by the S2social W&B run)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; L=$R/cw_life5_g0s
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
T="$PY scripts/cw_test5.py --life $L"
log "indep: the rule and fixed arms (they never read emotion's act values)"
( $T --task pushing --mind "$B" --arms rule --tag _rule > $L/t_push_rule.txt 2>&1 && mark ts_push_rule ) &
( $T --task picking --mind "$MK" --arms rule --final 50 --tag _rule > $L/t_pick_rule.txt 2>&1 && mark ts_pick_rule ) &
( $T --task picking --mind "$MK" --arms fixed --final 50 --tag _fixed > $L/t_pick_fixed.txt 2>&1 && mark ts_pick_fixed ) &
wait
mark indep
