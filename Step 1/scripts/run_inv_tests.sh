#!/usr/bin/env bash
# The invulnerable control's tests (S3's chain D tests), run as soon as its life is done (OBS 5.139); S3 later finds
# them done (cw_test5 skips protocols already in its results file).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; INV=$R/cw_life5_inv
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
SB=P0,P6,P8,P9,P11
[ -f $INV/mind4.pt ] || { log "inv tests: the control has not lived"; exit 1; }
log "the control's tests started"
T="$PY scripts/cw_test5.py --life $INV"
( $T --task pushing --mind "$B" --arms emotion --tag _emotion > $INV/t_push_emotion.txt 2>&1 && \
  $T --task pushing --mind "$B" --arms z_mean --protocols $SB --tag _zmean --zref_from $INV/test5_pushing_emotion.json \
     > $INV/t_push_zmean.txt 2>&1 && mark tinv_push ) &
( $T --task picking --mind "$MK" --arms emotion --tag _emotion > $INV/t_pick_emotion.txt 2>&1 && mark tinv_pick ) &
wait
