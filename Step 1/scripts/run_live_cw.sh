#!/usr/bin/env bash
# Living MU (OBS 5.97: L1-L3) on one life's model (OBS 5.109), after its tests: 12 episodes of never-seen space B
# (P11, pushing), 64 robots, acting as the life chose; static / uniform / emotion online learning side by side, then
# each scored back in space A (P10). Markers only on success; LIVE at the end.
#   bash scripts/run_live_cw.sh            (on the box, from "Step 1", once cw_stage_ALL.done exists)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=/venv/main/bin/python
R=results
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue2.log; }
while [ ! -f $R/cw_stage_ALL.done ]; do sleep 20; done
log "living MU started"
for arm in static uniform emotion; do
  $PY scripts/cw_live.py --model $R/cw_life/model.pt --choice $R/cw_life/choice.json --out $R/cw_live_life \
      --arms $arm > $R/cw_live_life_$arm.txt 2>&1 && touch $R/cw_stage_live_$arm.done &
done
wait
touch $R/cw_stage_LIVE.done; log "stage LIVE done"
