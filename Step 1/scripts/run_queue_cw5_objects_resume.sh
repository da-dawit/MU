#!/usr/bin/env bash
# The object-centric half of run_queue_cw5_objects.sh again, after its play failed on numpy 2's str_ reaching the
# simulator (fixed): play in four tasks, the object world model, the object planner on every task. The safe tests of
# the first queue keep running; this queue marks objects5 and NEXT when every heavy process is done.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; OB=$R/cw_objects5; mkdir -p $OB
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5|cw_pick_diag5|collect_objects5|train_objworld5|cw_objplan_test5)\.py'; }
slot() { sleep 45; while [ "$(heavy)" -ge 4 ]; do sleep 30; done; }
log "objects5 resume: play, the object world model, the object planner"
$PY scripts/collect_objects5.py --tasks pushing,picking,stacking2,pick_and_place --out $OB --n 64 --episodes 20 > $OB/collect.txt 2>&1 \
  && $PY scripts/train_objworld5.py --data $OB --out $OB/objworld.pt --steps 20000 > $OB/train.txt 2>&1 && mark objworld \
  || log "objects5 resume: play or the object world model FAILED"
if [ -f $R/cw_stage_objworld.done ]; then
  for task in pushing picking stacking2 pick_and_place; do
    slot; ( $PY scripts/cw_objplan_test5.py --model $OB/objworld.pt --task $task --final 50 --out $OB \
              > $OB/t_objplan_$task.txt 2>&1 && mark op_$task ) &
  done
fi
sleep 60; while [ "$(heavy)" -gt 0 ]; do sleep 60; done
mark objects5
mark NEXT
