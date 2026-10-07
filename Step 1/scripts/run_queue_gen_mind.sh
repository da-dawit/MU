#!/usr/bin/env bash
# Parent and child across generations (OBS 5.63, ~15 min), then the mind batch (OBS 5.61, ~25 min), one box.
#   bash scripts/run_queue_gen_mind.sh [PAR_CPU=auto|N]
set -uo pipefail
cd "$(dirname "$0")/.."
bash scripts/run_queue_gen.sh "${1:-auto}" results/gen
bash scripts/run_queue_mind.sh "${1:-auto}" results/mind
