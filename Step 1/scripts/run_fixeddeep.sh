#!/usr/bin/env bash
# After generation 0 has lived: the fixed arm at the deepest thinking on P0, P6, P8, P9, P11 (OBS 5.138)
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
R=results; L=$R/cw_life5_g0
until [ -f $R/cw_stage_g0_life.done ]; do sleep 30; done
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
/venv/main/bin/python scripts/cw_test5.py --life $L --task pushing --mind "$B" --arms fixed_deep --protocols P0,P6,P8,P9,P11 \
    --tag _fixeddeep > $L/t_push_fixeddeep.txt 2>&1 && touch $R/cw_stage_t_push_fixeddeep.done
echo "$(date -u +%H:%M:%S) fixed_deep done" >> $R/cw_queue5.log
