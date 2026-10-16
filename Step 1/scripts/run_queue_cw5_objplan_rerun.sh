#!/usr/bin/env bash
# The object planner on the four benchmark tasks again, with the reach weight that works (2, OBS 5.151); the first
# tests (0.5) moved the hand away from every block and scored 0. Into free slots; the hard queue marks NEXT at its end.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=/venv/main/bin/python
R=results; OB=$R/cw_objects5
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5|cw_pick_diag5|collect_objects5|train_objworld5|cw_objplan_test5)\.py'; }
slot() { sleep 45; while [ "$(heavy)" -ge 4 ]; do sleep 30; done; }
log "objplan rerun: the four tasks with reach weight 2"
for task in pushing picking stacking2 pick_and_place; do
  slot; ( $PY scripts/cw_objplan_test5.py --model $OB/objworld.pt --task $task --final 50 --out $OB \
            > $OB/t_objplan_$task.txt 2>&1 && mark op2_$task ) &
done
wait
