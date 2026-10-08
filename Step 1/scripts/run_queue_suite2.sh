#!/usr/bin/env bash
# The suite again with the FIXED emotion v2 (OBS 5.66: looks x trust, mood from genuine surprise, cases judged on what they
# know, trusted-wrong-share weighting, change-point group shock, hcp 0.5), on FRESH seeds: S1-S7 re-tested unchanged.
#   bash scripts/run_queue_suite2.sh [PAR_CPU] [OUT=results/suite2]
cd "$(dirname "$0")/.."
export SEEDS="130 131 132 133 134 135 136 137 138 139" GEN_SEEDS="140 141 142 143 144 145 146 147 148 149"
bash scripts/run_queue_suite.sh "${1:-auto}" "${2:-results/suite2}"
