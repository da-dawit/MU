#!/usr/bin/env bash
# The six-hour package (OBS 5.146; Dawit has ~6 h of box): what a short box can answer before S3 gets a box of its own.
#   B  shift test: emotion, its average feeling (z_mean) and fixed, every episode's physics shifting midway, space B,
#      50 episodes, the same shifts for every arm: does the moment's feeling pay when the world changes?
#   C  the call's certain cost exact and gated by someone being there (run_queue_cw5_exact.sh's six refits)
#   D  the face-normal grip: handover on P0 and P10d (reflex, hold, hold_face, free, free_face)
#   E  stacking2 seen as pushing, zero-shot: the layout checked first, then emotion and fixed, P0-P11, 50 episodes
# At most four heavy processes; B and C first. Generation 0 refit = results/cw_life5_g0s.
#   bash scripts/run_queue_cw5_six.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env                    # W&B's key, set on the box only (never in the repo)
PY=/venv/main/bin/python
R=results; L=$R/cw_life5_g0s
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5|cw_pick_diag5)\.py'; }
slot() { sleep 45; while [ "$(heavy)" -ge 4 ]; do sleep 30; done; }     # at most four heavy processes (OBS 5.141)
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
SB=P0,P6,P8,P9,P11
( $PY scripts/wb_stream.py --name six --until $R/cw_stage_six.done $L > $R/wb_stream_six.txt 2>&1 & )
log "six: shift test, exact call cost, face grip, stacking2"
ts() { $PY scripts/cw_test5.py --life $L --task pushing --mind "$B" --final 50 --protocols $SB --shift_p 1.0 "$@"; }
slot; ( ts --arms emotion --tag _shift_emotion > $L/t_shift_emotion.txt 2>&1 && mark sh_emotion ) &
slot; ( ts --arms z_mean --tag _shift_zmean --zref_from $L/test5_pushing_emotion.json > $L/t_shift_zmean.txt 2>&1 && mark sh_zmean ) &
slot; ( ts --arms fixed --tag _shift_fixed > $L/t_shift_fixed.txt 2>&1 && mark sh_fixed ) &
slot; ( bash scripts/run_queue_cw5_exact.sh > $R/cw_queue5_exact_stdout.txt 2>&1 ) &
slot; ( for pr in P0 P10d; do
          $PY scripts/cw_pick_diag5.py --life $L --mind "$MK" --arms reflex,hold,hold_face,free,free_face --protocol $pr \
              --out $L/pick_diag5_$pr.json > $L/pick_diag5_$pr.txt 2>&1 || log "six: grip $pr FAILED"
        done; mark grip_face ) &
if $PY scripts/check_stack2_layout.py > $L/stack2_layout.txt 2>&1; then
  T2="$PY scripts/cw_test5.py --life $L --task stacking2 --final 50"
  slot; ( $T2 --mind "$B" --arms emotion --tag _emotion > $L/t_stack_emotion.txt 2>&1 && mark st_emotion ) &
  slot; ( $T2 --mind "$B" --arms fixed --tag _fixed > $L/t_stack_fixed.txt 2>&1 && mark st_fixed ) &
else
  log "six: stacking2's layout is not as assumed; E skipped (see $L/stack2_layout.txt)"
fi
sleep 60; while [ "$(heavy)" -gt 0 ]; do sleep 60; done
$PY scripts/report_robust5.py --dir $R/cw_exact5 --ref $L > $R/cw_exact5/report.txt 2>&1 || true
mark six
mark NEXT
