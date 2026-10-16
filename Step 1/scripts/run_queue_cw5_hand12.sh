#!/usr/bin/env bash
# The general mind looking twelve steps ahead (OBS 5.152). With the learned hand (hand7.pt) and six steps, pushing P0
# scored 0: the honest hand moves 1-10 mm a step, so six steps could not take it round a block (the kinematic hand,
# imagining 20 mm a step, could). With twelve, 3 of 4 traced worlds pushed their block home. On one world type of
# every task (P0, or D0; 20 worlds), with the seven-task object model (objworld7.pt):
#   C12   solid tips, reach to the surface, the synergy, the kinematic hand, 12 steps ahead
#   H1-12 C12 with the learned hand (at 6 steps the honest hand, 1-10 mm a step, could not imagine going round a block)
#   H2-12 the learned hand, every tip to its spot beside the block at its height, the synergy, 12 steps
#   bash scripts/run_queue_cw5_hand12.sh          (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; OB=$R/cw_objects5; M=$OB/objworld7.pt; HM=$OB/hand7.pt
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5|cw_pick_diag5|collect_objects5|train_objworld5|cw_objplan_test5|cw_rollouts5|cw_objplan_rollouts5|loto_objworld5|train_hand5)\.py'; }
slot() { sleep 20; while [ "$(heavy)" -ge 4 ]; do sleep 15; done; }
log "hand12: twelve steps ahead (C12 kinematic, H1-12 learned hand, H2-12 learned hand beside) on every task"
scr() {
  local cfg=$1 task=$2; shift 2
  local s=256; [ $task = creative_stacked_blocks ] && s=64
  $PY scripts/cw_objplan_test5.py --model $M --hand $HM --task $task --final 20 --protocols P0,D0 --samples $s \
      --out $OB --tag _scr$cfg "$@" > $OB/t_scr${cfg}_$task.txt 2>&1 || log "hand5: $cfg $task FAILED"
}
for task in pushing picking stacking2 pick_and_place general towers creative_stacked_blocks; do
  slot; ( scr C12 $task --solid 1 --reach surface --synergy 1 --H 12 --hand "" ) &
  slot; ( scr H1-12 $task --solid 1 --reach surface --synergy 1 --H 12 ) &
  slot; ( scr H2-12 $task --solid 1 --reach beside --synergy 1 --H 12 ) &
done
sleep 30; while [ "$(pgrep -fc '^/venv/main/bin/python scripts/cw_objplan_test5.py.*--hand')" -gt 0 ]; do sleep 20; done
mark hand12
