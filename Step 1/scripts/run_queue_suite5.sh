#!/usr/bin/env bash
# FINAL CONFIRMATION (OBS 5.68): the final MU-2 (mu2e5: emotion v2 + blame by looks + the feel law) on BRAND-NEW seeds
# 150-159 (dynasties 160-169, raised by mu2eg5), every agent re-run; S1-S7 and GN1-GN6 unchanged.
cd "$(dirname "$0")/.."
export SEEDS="150 151 152 153 154 155 156 157 158 159" GEN_SEEDS="160 161 162 163 164 165 166 167 168 169"
export AGENTS="rl2 varibad ppo td3 mu2e5 mu2e mu2e_noemotion mu2e5_visual ladder oracle"
export GEN_ARMS="mu2eg5 mu2eg5_alone mu2eg5_oracle mu2eg5_calls"
export SUITE_MU=mu2e5 SUITE_VIS=mu2e5_visual
bash scripts/run_queue_suite.sh "${1:-auto}" "${2:-results/suite5}"
