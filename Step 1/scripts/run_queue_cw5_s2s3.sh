#!/usr/bin/env bash
# S2 then S3 on a box already set up (OBS 5.135): no setup, smoke or record GIFs again.
#   bash scripts/run_queue_cw5_s2s3.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
R=results
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
bash scripts/run_queue_cw5_s2.sh
if [ -f $R/cw_life5_g0/mind4.pt ]; then bash scripts/run_queue_cw5_s3.sh; else log "S3 skipped: generation 0 did not finish"; fi
mark NEXT
