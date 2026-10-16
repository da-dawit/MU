#!/usr/bin/env bash
# The general mind with a learned body (OBS 5.152): the seven-task object model (objworld7.pt) and the hand model
# (hand7.pt, 97-99% of the fingertips' departures from their commands explained) on one world type of every task
# (P0, or D0; 20 worlds):
#   H1  solid tips, reach to the surface, the synergy, the learned hand
#   H2  solid tips, every tip to its spot beside the block at its height, the synergy, the learned hand
#   H3  H1 with a trajectory per model member (PETS)
#   bash scripts/run_queue_cw5_hand.sh            (on the box, from "Step 1")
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
log "hand5: the general mind with the learned hand (H1 surface, H2 beside, H3 per-member) on every task"
scr() {
  local cfg=$1 task=$2; shift 2
  local s=256; [ $task = creative_stacked_blocks ] && s=64
  $PY scripts/cw_objplan_test5.py --model $M --hand $HM --task $task --final 20 --protocols P0,D0 --samples $s \
      --out $OB --tag _scr$cfg "$@" > $OB/t_scr${cfg}_$task.txt 2>&1 || log "hand5: $cfg $task FAILED"
}
for task in pushing picking stacking2 pick_and_place general towers creative_stacked_blocks; do
  slot; ( scr H1 $task --solid 1 --reach surface --synergy 1 ) &
  slot; ( scr H2 $task --solid 1 --reach beside --synergy 1 ) &
  slot; ( scr H3 $task --solid 1 --reach surface --synergy 1 --members each ) &
done
sleep 30; while [ "$(pgrep -fc '^/venv/main/bin/python scripts/cw_objplan_test5.py.*--hand')" -gt 0 ]; do sleep 20; done
mark hand5
