#!/usr/bin/env bash
# One configuration for every task (ADR-E54): which vigor and grip-load coupling serve picking, pick-and-place and
# stacking2 together? A: vigor 0.15, no coupling. B: vigor 0.05, coupling 0.25. (v5 had neither; v6 had 0.15 and 0.5.)
#   bash scripts/run_queue_cw5_think_ab.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; OB=$R/cw_objects5; TH=$R/cw_think5
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|collect_objects5|train_objworld5|cw_objplan_test5|cw_think_test5|loto_objworld5|train_hand5)\.py'; }
slot() { sleep 10; while [ "$(heavy)" -ge 4 ]; do sleep 10; done; }
log "think_v6AB: vigor and grip-load coupling, one setting for all"
for v in A B; do
  if [ $v = A ]; then VG=0.15; CP=0.0; else VG=0.05; CP=0.25; fi
  for task in picking pick_and_place stacking2; do
    slot; ( MU3_VIGOR=$VG MU3_COUPLE=$CP $PY scripts/cw_think_test5.py --task $task --plays $OB/play1,$OB/play2 --out $TH \
              --protocols P0 --tag _v6$v > $TH/t_${task}_v6$v.txt 2>&1 || log "think_v6AB: $task $v FAILED" ) &
  done
done
sleep 20; while [ "$(pgrep -fc '^/venv/main/bin/python scripts/cw_think_test5.py')" -gt 0 ]; do sleep 10; done
mark think_v6AB
