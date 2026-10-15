#!/usr/bin/env bash
# Resume after a lost box (OBS 5.140): a saved generation 0 (results/cw_life5_g0: model, mind, memory, partial test
# files) gets its unfinished S2 tests (cw_test5 skips finished protocols), its report and rollouts; then S3 (generation
# 1, and the invulnerable control's life if it is not here).
#   bash scripts/run_queue_cw5_resume.sh            (on the box, from "Step 1"; started by scripts/launch_resume.sh)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; L=$R/cw_life5_g0; mkdir -p $R
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
[ -x /tmp/cw38/bin/python ] || bash scripts/check_causalworld.sh > $R/cw_setup.log 2>&1
/tmp/cw38/bin/python -c "import causal_world" || { log "CausalWorld setup FAILED"; mark NEXT; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/cw_setup.log 2>&1
mark setup
[ -f $L/mind4.pt ] || { log "resume: no saved generation 0 in $L"; mark NEXT; exit 1; }
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
SB=P0,P6,P8,P9,P11
log "resume: S2's remaining tests on the saved generation 0"
( $PY scripts/wb_stream.py --name S2resume --until $R/cw_stage_S2.done $L > $R/wb_stream_S2resume.txt 2>&1 & )
T="$PY scripts/cw_test5.py --life $L"
( $T --task pushing --mind "$B" --arms emotion --tag _emotion > $L/t_push_emotion.txt 2>&1 && \
  $T --task pushing --mind "$B" --arms z_mean --protocols $SB --tag _zmean --zref_from $L/test5_pushing_emotion.json \
     > $L/t_push_zmean.txt 2>&1 && mark t_push_a ) &
( $T --task pushing --mind "$B" --arms fixed --tag _fixed > $L/t_push_fixed.txt 2>&1 && \
  $T --task pushing --mind "$B" --arms fixed_deep --protocols $SB --tag _fixeddeep > $L/t_push_fixeddeep.txt 2>&1 && \
  mark t_push_fixed ) &
( $T --task pushing --mind "$B" --arms z_shuffle,memory_off,link_off --protocols $SB --tag _lesions \
     > $L/t_push_lesions.txt 2>&1 && mark t_push_lesions ) &
wait                                            # pushing first (the claims); then picking, at 50 episodes
( $T --task picking --mind "$MK" --arms emotion --final 50 --tag _emotion > $L/t_pick_emotion.txt 2>&1 && mark t_pick_emotion ) &
( $T --task picking --mind "$MK" --arms fixed --final 50 --tag _fixed > $L/t_pick_fixed.txt 2>&1 && mark t_pick_fixed ) &
wait
$PY scripts/report_mu4.py --life $L --out $L/report.txt > /dev/null 2>&1 || log "report FAILED"
RO="$PY scripts/cw_rollouts5.py --life $L"
for pk in first gap; do
  $RO --task pushing --mind "$B" --protocols P0,P6,P11 --pick $pk >> $L/rollouts.txt 2>&1 || log "rollouts pushing $pk FAILED"
done
mark S2
bash scripts/run_queue_cw5_s3.sh
mark NEXT
