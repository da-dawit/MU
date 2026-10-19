#!/usr/bin/env bash
# MU-3, one configuration, on every protocol (ADR-E56): pushing, picking, pick_and_place, stacking2 on CausalWorld's
# P0-P11 (stacking2 has no P3), 20 worlds each, each task's own episode length; towers on its five worlds D0-D4.
#   bash scripts/run_queue_cw5_think_full.sh <tag>            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; OB=$R/cw_objects5; TH=$R/cw_think5; TAG=$1
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|collect_objects5|train_objworld5|cw_objplan_test5|cw_think_test5|loto_objworld5|train_hand5)\.py'; }
slot() { sleep 10; while [ "$(heavy)" -ge 4 ]; do sleep 10; done; }
( $PY scripts/wb_stream.py --name think$TAG --until $R/cw_stage_think$TAG.done $TH > $R/wb_stream_think$TAG.txt 2>&1 & )
log "think$TAG: MU-3 on every protocol"
P=P0,P1,P2,P3,P4,P5,P6,P7,P8,P9,P10,P11
th() { local task=$1; shift
       $PY scripts/cw_think_test5.py --task $task --plays $OB/play1,$OB/play2 --out $TH --tag $TAG "$@" > $TH/t_$task$TAG.txt 2>&1 \
           || log "think$TAG: $task FAILED"; }
for task in picking pick_and_place stacking2 pushing; do slot; ( th $task --protocols $P ) & done
slot; ( th towers --protocols D0,D1,D2,D3,D4 ) &
sleep 30; while [ "$(pgrep -fc '^/venv/main/bin/python scripts/cw_think_test5.py')" -gt 0 ]; do sleep 15; done
mark think$TAG
