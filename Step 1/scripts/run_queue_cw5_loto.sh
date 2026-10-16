#!/usr/bin/env bash
# Does the object world model understand a task it has never seen? (OBS 5.152; loto_objworld5.py): each of the seven
# tasks held out of training in turn, its held-out play predicted by a model from the other six, against the seven-task
# model; and violation of expectation (push, contact, direction) for both. Waits for a free slot (at most 4 heavy).
#   bash scripts/run_queue_cw5_loto.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; OB=$R/cw_objects5
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5|cw_pick_diag5|collect_objects5|train_objworld5|cw_objplan_test5|cw_rollouts5|cw_objplan_rollouts5|loto_objworld5|train_hand5)\.py'; }
slot() { sleep 20; while [ "$(heavy)" -ge 4 ]; do sleep 15; done; }
( $PY scripts/wb_stream.py --name loto5 --until $R/cw_stage_loto5.done $OB > $R/wb_stream_loto5.txt 2>&1 & )
slot
log "loto5: each task held out of the object model's training; violation of expectation"
$PY scripts/loto_objworld5.py --data $OB/play2 --seen $OB/objworld7.pt --out $OB/loto.json > $OB/loto.txt 2>&1 \
    && mark loto5 || { log "loto5: FAILED"; touch $R/cw_stage_loto5.done; }
