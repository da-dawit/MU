#!/usr/bin/env bash
# Harder benchmark tasks again (OBS 5.151): towers and general start the robot raised, its fingers straight up, where
# the fingertips' inverse kinematics is singular, so the first play never reached a block (towers: 0.00 mm a step).
# Every episode of a task without protocols now starts at the robot's rest pose, as the four benchmark tasks do, and its
# masses and frictions are set directly (CausalWorld refused all 2,560 draws in general and creative_stacked_blocks:
# its feasibility check fails while their drop-placed blocks settle), and play gathers the fingertips beside the object
# at its own height (one rule for every task; a block now moves in 31% of towers' play steps, was 1.6%). Play again in
# all seven tasks (into play2/: the first model's record is kept), one model from all seven, then the object planner
# and a still hand (the floor) on each harder task, five physics draws x 20 worlds.
#   bash scripts/run_queue_cw5_hard2.sh            (on the box, from "Step 1")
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
rm -f $R/cw_stage_objworld7.done
log "hard5 (rest pose, direct physics, play beside the object): play in all seven tasks"
slot
mkdir -p $OB/play2
$PY scripts/collect_objects5.py --tasks towers,general,creative_stacked_blocks,pushing,picking,stacking2,pick_and_place \
    --out $OB/play2 --n 64 --episodes 20 > $OB/play2/collect.txt 2>&1 || log "hard5: play FAILED"
slot
$PY scripts/train_objworld5.py --data $OB/play2 --tasks pushing,picking,stacking2,pick_and_place,towers,general,creative_stacked_blocks \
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
