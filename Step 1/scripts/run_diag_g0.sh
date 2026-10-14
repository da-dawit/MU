#!/usr/bin/env bash
# Cheap diagnostics on a generation 0 that has lived (OBS 5.133): instead of the full tests, what is wrong and why.
#   the report on the life's record (A, E', G4, G5, memory, the parent's learned relief), the picking handover
#   diagnostic, and emotion against the fixed acts on P0, P6, P11 at 32 episodes each.
#   bash scripts/run_diag_g0.sh            (on the box, from "Step 1", after cw_life5_g0 has saved)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; L=$R/cw_life5_g0
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
[ -f $L/mind4.pt ] || { log "diag: generation 0 has not saved"; exit 1; }
log "diag: started"

( $PY scripts/report_mu4.py --life $L --out $L/report_life.txt > /dev/null 2>&1 && mark diag_report ) &
( $PY scripts/cw_pick_diag5.py --life $L --mind "$MK" > $L/pick_diag5.txt 2>&1 && mark diag_pick ) &
( $PY scripts/cw_test5.py --life $L --task pushing --mind "$B" --arms emotion --protocols P0,P6,P11 --final 32 \
     --tag _diag_emotion > $L/t_diag_emotion.txt 2>&1 && mark diag_emotion ) &
( $PY scripts/cw_test5.py --life $L --task pushing --mind "$B" --arms fixed --protocols P0,P6,P11 --final 32 \
     --tag _diag_fixed > $L/t_diag_fixed.txt 2>&1 && mark diag_fixed ) &
wait
mark diag
