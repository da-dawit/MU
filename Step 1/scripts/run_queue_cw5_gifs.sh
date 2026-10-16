#!/usr/bin/env bash
# Rollout GIFs of the general mind (object world model + planner, one configuration for every task) on all seven
# tasks (the understanding test runs on its own: run_queue_cw5_loto.sh). Arguments: the model, then the planner's
# options, e.g.
#   bash scripts/run_queue_cw5_gifs.sh results/cw_objects5/objworld7.pt --solid 1 --reach surface --synergy 1
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; OB=$R/cw_objects5; M=$1; shift
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5|cw_pick_diag5|collect_objects5|train_objworld5|cw_objplan_test5|cw_rollouts5|cw_objplan_rollouts5|loto_objworld5)\.py'; }
slot() { sleep 20; while [ "$(heavy)" -ge 4 ]; do sleep 15; done; }
( $PY scripts/wb_stream.py --name gifs5 --until $R/cw_stage_gifs5.done $OB > $R/wb_stream_gifs5.txt 2>&1 & )
log "gifs5: the general mind on all seven tasks ($M $*)"
slot; ( $PY scripts/cw_objplan_rollouts5.py --model $M --tasks pushing,picking,stacking2,pick_and_place --out $OB/rollouts "$@" \
          > $OB/rollouts_bench.txt 2>&1 || log "gifs5: benchmark-task GIFs FAILED" ) &
slot; ( $PY scripts/cw_objplan_rollouts5.py --model $M --tasks towers,general --out $OB/rollouts "$@" \
          > $OB/rollouts_hard.txt 2>&1 || log "gifs5: towers/general GIFs FAILED" ) &
slot; ( $PY scripts/cw_objplan_rollouts5.py --model $M --tasks creative_stacked_blocks --samples 64 --out $OB/rollouts "$@" \
          > $OB/rollouts_creative.txt 2>&1 || log "gifs5: creative GIFs FAILED" ) &
sleep 30; while [ "$(pgrep -fc '^/venv/main/bin/python scripts/(cw_objplan_rollouts5|loto_objworld5)\.py')" -gt 0 ]; do sleep 20; done
mark gifs5
