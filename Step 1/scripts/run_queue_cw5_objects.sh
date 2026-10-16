#!/usr/bin/env bash
# The next box's first run (ADR-E54; OBS 5.149), about 2 hours, at most four heavy processes:
#   1  safe improvement: the committee mind (cw_life5_g0p) leaving defaults only on sure evidence, kappa 1 and 2,
#      pushing's 12 protocols, 50 episodes; fixed, the rule and always-deepest carry over (paired seeds)
#   2  object-centric: play in pushing, picking, stacking2, pick_and_place (masses and frictions drawn, P10/P11 worlds);
#      one object world model from it all; the object planner on every task's protocols (no emotion, no task settings)
#   bash scripts/run_queue_cw5_objects.sh            (on the box, from "Step 1"; started by scripts/launch_objects5.sh)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env                    # W&B's key, set on the box only (never in the repo)
PY=/venv/main/bin/python
R=results; P=$R/cw_life5_g0p; OB=$R/cw_objects5; mkdir -p $OB
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5|cw_pick_diag5|collect_objects5|train_objworld5|cw_objplan_test5)\.py'; }
slot() { sleep 45; while [ "$(heavy)" -ge 4 ]; do sleep 30; done; }     # at most four heavy processes (OBS 5.141)
[ -x /tmp/cw38/bin/python ] || bash scripts/check_causalworld.sh > $R/cw_setup.log 2>&1
/tmp/cw38/bin/python -c "import causal_world" || { log "CausalWorld setup FAILED"; mark NEXT; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/cw_setup.log 2>&1
mark setup
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
( $PY scripts/wb_stream.py --name objects5 --until $R/cw_stage_objects5.done $P $OB > $R/wb_stream_objects5.txt 2>&1 & )
log "objects5: safe improvement on the committee; object-centric play, model and planner"
ts() { $PY scripts/cw_test5.py --life $P --task pushing --mind "$B" --final 50 --arms safe "$@"; }
slot; ( ts --safe_kappa 1.0 --tag _safe1 > $P/t_safe1.txt 2>&1 && mark safe1 ) &
slot; ( ts --safe_kappa 2.0 --tag _safe2 > $P/t_safe2.txt 2>&1 && mark safe2 ) &
slot
( $PY scripts/collect_objects5.py --tasks pushing,picking,stacking2,pick_and_place --out $OB --n 64 --episodes 20 \
      > $OB/collect.txt 2>&1 && \
  $PY scripts/train_objworld5.py --data $OB --out $OB/objworld.pt --steps 20000 > $OB/train.txt 2>&1 && mark objworld \
  || log "objects5: play or the object world model FAILED" ) &
pid=$!; wait $pid
if [ -f $R/cw_stage_objworld.done ]; then
  for task in pushing picking stacking2 pick_and_place; do
    slot; ( $PY scripts/cw_objplan_test5.py --model $OB/objworld.pt --task $task --final 50 --out $OB \
              > $OB/t_objplan_$task.txt 2>&1 && mark op_$task ) &
  done
fi
sleep 60; while [ "$(heavy)" -gt 0 ]; do sleep 60; done
mark objects5
mark NEXT
