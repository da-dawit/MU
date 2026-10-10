#!/usr/bin/env bash
# Living MU v2 (OBS 5.113): as run_live_cw.sh, but learning while living replays the life's own experience alongside
# the new (half of every batch), at a smaller learning rate, so learning space B need not overwrite what was known.
#   bash scripts/run_live2_cw.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=/venv/main/bin/python
R=results
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue3.log; }
log "living MU v2 (replay) started"
for arm in static uniform emotion; do
  $PY scripts/cw_live.py --model $R/cw_life/model.pt --choice $R/cw_life/choice.json --out $R/cw_live2 --arms $arm \
      --replay $R/cw_life/experience.npz --replay_frac 0.5 --lr 1e-4 > $R/cw_live2_$arm.txt 2>&1 \
      && touch $R/cw_stage_live2_$arm.done &
done
wait
touch $R/cw_stage_LIVE2.done; log "stage LIVE2 done"
