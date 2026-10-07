#!/usr/bin/env bash
# Runs the emotion batch, then the MU-Bench v2 batch, in one box session (OBS 5.60).
#   bash scripts/run_queue_emo_b2.sh [PAR_CPU=auto|N]
# Each part has its own smoke gate, verdict, upload and DONE marker (results/emo/DONE, then results/b2/DONE), so the
# emotion results can be pulled while the v2 batch runs.
PAR_CPU="${1:-auto}"
cd "$(dirname "$0")/.."
bash scripts/run_queue_emo.sh "$PAR_CPU" results/emo
bash scripts/run_queue_b2.sh "$PAR_CPU" results/b2
echo "ALL BATCHES DONE"
