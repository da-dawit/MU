#!/usr/bin/env bash
# The planner screen again (OBS 5.152) with the model from both plays (objworld7b.pt: the four benchmark tasks' first
# play, which approaches an object from one side, and every task's second, which gathers beside it): planners B, C, D
# of run_queue_cw5_planner.sh on one world type of every task (20 worlds), and the first model (objworld.pt, the first
# play only) with planner D on the four benchmark tasks (E).
#   bash scripts/run_queue_cw5_planner2.sh            (on the box, from "Step 1"; waits for objworld7b.pt)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; OB=$R/cw_objects5
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5|cw_pick_diag5|collect_objects5|train_objworld5|cw_objplan_test5|cw_rollouts5|cw_objplan_rollouts5|loto_objworld5)\.py'; }
slot() { sleep 20; while [ "$(heavy)" -ge 4 ]; do sleep 15; done; }
while ! grep -q "saved" $OB/train7b.txt 2>/dev/null; do
  pgrep -f '^/venv/main/bin/python scripts/train_objworld5.py' > /dev/null || { log "planner2: objworld7b FAILED"; exit 1; }
  sleep 20
done
log "planner2: B, C, D with the model from both plays; E = the first model with D"
scr() {
  local cfg=$1 model=$2 task=$3; shift 3
  local s=256; [ $task = creative_stacked_blocks ] && s=64
  $PY scripts/cw_objplan_test5.py --model $model --task $task --final 20 --protocols P0,D0 --samples $s --out $OB \
      --tag _scr$cfg "$@" > $OB/t_scr${cfg}_$task.txt 2>&1 || log "planner2: $cfg $task FAILED"
}
for task in pushing picking general stacking2 pick_and_place towers creative_stacked_blocks; do
  slot; ( scr 7bB $OB/objworld7b.pt $task --solid 1 --reach surface ) &
  slot; ( scr 7bC $OB/objworld7b.pt $task --solid 1 --reach surface --synergy 1 ) &
  slot; ( scr 7bD $OB/objworld7b.pt $task --solid 1 --reach hand --synergy 1 ) &
done
for task in pushing picking stacking2 pick_and_place; do
  slot; ( scr 1E $OB/objworld.pt $task --solid 1 --reach hand --synergy 1 ) &
done
sleep 30; while [ "$(pgrep -fc '^/venv/main/bin/python scripts/cw_objplan_test5.py')" -gt 0 ]; do sleep 20; done
mark screen5b
