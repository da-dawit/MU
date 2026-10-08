#!/usr/bin/env bash
# Add-on (OBS 5.67): blame by looks (mu2e4) and blame by looks + the feel law (mu2e5), seeds 130-139, every task.
cd "$(dirname "$0")/.."
AGENTS="mu2e4 mu2e5" bash scripts/run_queue_suite3.sh "${1:-auto}" "${2:-results/suite4}"
