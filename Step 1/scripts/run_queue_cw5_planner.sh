#!/usr/bin/env bash
# The general mind's planner with core knowledge of objects (OBS 5.152): a screen of four planners on one world type
# of every task (P0, or D0 for a task without protocols; 20 worlds each), all with the seven-task model:
#   A  the first planner (the hand's centre reaches for the block's centre; tips may enter blocks in imagination)
#   B  solid fingertips, reach to the surface (the nearest tip)
#   C  B + the hand synergy (a common move, a closing one, small own ones)
#   D  solid fingertips, the whole hand reaching (every tip to the surface), the synergy
#   bash scripts/run_queue_cw5_planner.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; OB=$R/cw_objects5; M=$OB/objworld7.pt
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5|cw_pick_diag5|collect_objects5|train_objworld5|cw_objplan_test5|cw_rollouts5|cw_objplan_rollouts5)\.py'; }
slot() { sleep 20; while [ "$(heavy)" -ge 4 ]; do sleep 15; done; }
( $PY scripts/wb_stream.py --name planner5 --until $R/cw_stage_planner5.done $OB > $R/wb_stream_planner5.txt 2>&1 & )
log "planner5: a screen of four planners (A first, B solid+surface, C +synergy, D whole hand) on every task"
scr() {
  local cfg=$1 task=$2; shift 2
  local s=256; [ $task = creative_stacked_blocks ] && s=64
  $PY scripts/cw_objplan_test5.py --model $M --task $task --final 20 --protocols P0,D0 --samples $s --out $OB \
      --tag _scr$cfg "$@" > $OB/t_scr${cfg}_$task.txt 2>&1 || log "planner5: $cfg $task FAILED"
}
for task in pushing picking general stacking2 pick_and_place towers creative_stacked_blocks; do
  slot; ( scr A $task ) &
  slot; ( scr B $task --solid 1 --reach surface ) &
  slot; ( scr C $task --solid 1 --reach surface --synergy 1 ) &
  slot; ( scr D $task --solid 1 --reach hand --synergy 1 ) &
done
sleep 30; while [ "$(pgrep -fc '^/venv/main/bin/python scripts/cw_objplan_test5.py')" -gt 0 ]; do sleep 20; done
mark screen5
mark planner5
