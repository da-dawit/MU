#!/usr/bin/env bash
# ADR-E53 stage S2 (math/17 §6): generation 0. One life of MU v4 learning pushing and picking with the frozen body
# constants (OBS 5.118), a caregiver who answers, and mid-episode shifts; then CausalWorld's protocols, every arm with
# the same standard body, as parallel processes (one results file each):
#   pushing: emotion (all 12) then z_mean (5); fixed (all 12); z_shuffle, memory_off, link_off (5: P0, P6, P8, P9, P11)
#   picking: emotion, fixed, memory_off (all 12)
#   bash scripts/run_queue_cw5_s2.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env                    # W&B's key, set on the box only (never in the repo)
PY=/venv/main/bin/python
R=results; L=$R/cw_life5_g0
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
BODY='{"delta0": 0.001, "k_m": 0.000665, "k_t": 0.0001, "phi_comfort": 1.67, "phi_ref": 1.67, "k_w": 0.0008}'
BT='{"pushing": {"k_f": 0.00335}, "picking": {"k_f": 0.0676}}'      # picking breaks even at success 0.03 (OBS 5.121)
log "S2: generation 0 started"
( $PY scripts/wb_stream.py --name S2 --until $R/cw_stage_S2.done $L > $R/wb_stream_S2.txt 2>&1 & )   # results leave the box
$PY scripts/cw_life5.py --tasks pushing,picking --out $L --caregiver answer --body "$BODY" --body_task "$BT" \
    --mind_pushing "$B" --mind_picking "$MK" > $R/cw_life5_g0_stdout.txt 2>&1 && mark g0_life \
    || { log "g0 life FAILED"; mark S2; exit 1; }
SB=P0,P6,P8,P9,P11
T="$PY scripts/cw_test5.py --life $L"
( $T --task pushing --mind "$B" --arms emotion --tag _emotion > $L/t_push_emotion.txt 2>&1 && \
  $T --task pushing --mind "$B" --arms z_mean --protocols $SB --tag _zmean --zref_from $L/test5_pushing_emotion.json \
     > $L/t_push_zmean.txt 2>&1 && mark t_push_a ) &
( $T --task pushing --mind "$B" --arms fixed --tag _fixed > $L/t_push_fixed.txt 2>&1 && mark t_push_fixed ) &
( $T --task pushing --mind "$B" --arms z_shuffle,memory_off,link_off --protocols $SB --tag _lesions \
     > $L/t_push_lesions.txt 2>&1 && mark t_push_lesions ) &
( $T --task picking --mind "$MK" --arms emotion --tag _emotion > $L/t_pick_emotion.txt 2>&1 && mark t_pick_emotion ) &
( $T --task picking --mind "$MK" --arms fixed --tag _fixed > $L/t_pick_fixed.txt 2>&1 && mark t_pick_fixed ) &
( $T --task picking --mind "$MK" --arms memory_off --tag _memoff > $L/t_pick_memoff.txt 2>&1 && mark t_pick_memoff ) &
( $PY scripts/cw_pick_diag5.py --life $L --mind "$MK" > $L/pick_diag5.txt 2>&1 && mark pick_diag5 ) &   # OBS 5.128
wait
$PY scripts/report_mu4.py --life $L --out $L/report.txt > /dev/null 2>&1 || log "report FAILED"
RO="$PY scripts/cw_rollouts5.py --life $L"                 # rollout GIFs: fixed | emotion on the same worlds
for pk in first gap; do
  $RO --task pushing --mind "$B" --protocols P0,P6,P11 --pick $pk >> $L/rollouts.txt 2>&1 || log "rollouts pushing $pk FAILED"
done
$RO --task picking --mind "$MK" --protocols P5,P7 --pick gap >> $L/rollouts.txt 2>&1 || log "rollouts picking FAILED"
mark S2
