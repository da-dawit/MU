#!/usr/bin/env bash
# MU-3 again on the five tasks after a fix (play is already there): bash scripts/run_queue_cw5_think_rerun.sh <tag>
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; OB=$R/cw_objects5; TH=$R/cw_think5; TAG=$1
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|collect_objects5|train_objworld5|cw_objplan_test5|cw_think_test5|loto_objworld5|train_hand5)\.py'; }
slot() { sleep 15; while [ "$(heavy)" -ge 4 ]; do sleep 10; done; }
( $PY scripts/wb_stream.py --name think5$TAG --until $R/cw_stage_think$TAG.done $TH > $R/wb_stream_think$TAG.txt 2>&1 & )
log "think$TAG: MU-3 rerun on five tasks"
th() { local task=$1; shift
       $PY scripts/cw_think_test5.py --task $task --plays $OB/play1,$OB/play2 --out $TH --tag $TAG "$@" > $TH/t_$task$TAG.txt 2>&1 \
           || log "think$TAG: $task FAILED"; }
for task in picking pick_and_place stacking2 pushing; do slot; ( th $task --protocols P0 ) & done
slot; ( th towers --protocols D0 ) &
sleep 30; while [ "$(pgrep -fc '^/venv/main/bin/python scripts/cw_think_test5.py')" -gt 0 ]; do sleep 15; done
mark think$TAG
