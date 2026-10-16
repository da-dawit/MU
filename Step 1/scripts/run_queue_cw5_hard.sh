#!/usr/bin/env bash
# Harder benchmark tasks (Dawit: "make sure we are doing harder benchamrk tasks as well!"; ADR-E54): CausalWorld's
# towers and general (5 blocks, 5 goals) and creative_stacked_blocks (24 blocks, 6 goals). They have no benchmark
# protocols, so worlds start from new goals drawn by each task's own sampler (seeded). After the first object world
# model: play in the three, one model from all seven tasks, then the object planner (and a still hand, the floor) on
# each, five goal draws x 20 worlds. stacked_blocks (35 blocks) waits for a cheaper model (messages from near objects).
#   bash scripts/run_queue_cw5_hard.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; OB=$R/cw_objects5
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5|cw_pick_diag5|collect_objects5|train_objworld5|cw_objplan_test5)\.py'; }
slot() { sleep 45; while [ "$(heavy)" -ge 4 ]; do sleep 30; done; }
( $PY scripts/wb_stream.py --name hard5 --until $R/cw_stage_hard5.done $OB > $R/wb_stream_hard5.txt 2>&1 & )
while [ ! -f $R/cw_stage_objworld.done ]; do sleep 30; done                  # the first model is trained
for i in $(seq 1 12); do [ "$(pgrep -fc '^/venv/main/bin/python scripts/cw_objplan_test5.py')" -ge 4 ] && break; sleep 20; done
pkill -f '^bash scripts/run_queue_cw5_objects_resume.sh'                    # this queue marks NEXT at the end instead
log "hard5: towers, general, creative_stacked_blocks"
slot
$PY scripts/collect_objects5.py --tasks towers,general,creative_stacked_blocks --out $OB --n 64 --episodes 20 \
    > $OB/collect_hard.txt 2>&1 || log "hard5: play FAILED"
slot
$PY scripts/train_objworld5.py --data $OB --tasks pushing,picking,stacking2,pick_and_place,towers,general,creative_stacked_blocks \
    --out $OB/objworld7.pt --steps 20000 > $OB/train7.txt 2>&1 && mark objworld7 || log "hard5: the seven-task model FAILED"
if [ -f $R/cw_stage_objworld7.done ]; then
  for task in towers general creative_stacked_blocks; do
    s=256; [ $task = creative_stacked_blocks ] && s=64
    slot; ( $PY scripts/cw_objplan_test5.py --model $OB/objworld7.pt --task $task --final 20 --samples $s --out $OB \
              > $OB/t_objplan_$task.txt 2>&1 && mark op_$task ) &
    slot; ( $PY scripts/cw_objplan_test5.py --model $OB/objworld7.pt --task $task --final 20 --null 1 --out $OB \
              > $OB/t_null_$task.txt 2>&1 && mark null_$task ) &
  done
fi
sleep 60; while [ "$(heavy)" -gt 0 ]; do sleep 60; done
mark hard5
mark objects5
mark NEXT
