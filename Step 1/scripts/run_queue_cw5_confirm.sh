#!/usr/bin/env bash
# Confirm safe improvement on fresh worlds (OBS 5.151): kappa 2 was chosen from {1, 2} on pushing's worlds j = 0-49;
# here it runs on j = 50-99 (paired with the fixed arm's second half), and kappa 3 on j = 0-49 (does more caution help
# more?). Then rollout GIFs of MU (safe kappa 2) against fixed acts in the four benchmark tasks, P0, P6 and P11 (world
# j = 0 of each, unselected).
#   bash scripts/run_queue_cw5_confirm.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; P=$R/cw_life5_g0p
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5|cw_pick_diag5|collect_objects5|train_objworld5|cw_objplan_test5|cw_rollouts5|cw_objplan_rollouts5)\.py'; }
slot() { sleep 45; while [ "$(heavy)" -ge 4 ]; do sleep 30; done; }
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
( $PY scripts/wb_stream.py --name confirm5 --until $R/cw_stage_confirm5.done $P > $R/wb_stream_confirm5.txt 2>&1 & )
log "confirm5: safe kappa 2 on fresh worlds (j 50-99), kappa 3 (j 0-49); MU rollout GIFs in four tasks"
ts() { $PY scripts/cw_test5.py --life $P --task pushing --mind "$B" --final 50 --arms safe "$@"; }
slot; ( ts --safe_kappa 2.0 --seed_from 50 --tag _safe2b > $P/t_safe2b.txt 2>&1 && mark safe2b ) &
slot; ( ts --safe_kappa 3.0 --tag _safe3 > $P/t_safe3.txt 2>&1 && mark safe3 ) &
for task in pushing stacking2 picking pick_and_place; do
  slot; $PY scripts/cw_rollouts5.py --life $P --task $task --mind "$B" --safe_kappa 2.0 --protocols P0,P6,P11 \
          --pick first --out $P/rollouts_safe2 > $P/rollouts_safe2_$task.txt 2>&1 || log "confirm5: rollouts $task FAILED"
done
mark rollouts5
sleep 60; while [ "$(pgrep -fc '^/venv/main/bin/python scripts/cw_test5.py')" -gt 0 ]; do sleep 60; done
mark confirm5
