#!/usr/bin/env bash
# ADR-E53 stages S2 and S3 in one schedule (OBS 5.128): the lives overlap wherever nothing waits on them.
#   chain D    the invulnerable control: its life, then its tests                    (needs nothing)
#   chain G0   generation 0's life                                                    (needs nothing)
#   once generation 0 has lived:
#   chain T0   its protocol tests, the picking handover diagnostic, its report and rollouts  -> stage S2
#   chain G1   generation 1's life, raised by generation 0, then its tests
#   at the end: generation 1's and the control's reports, each against generation 0       -> stage S3, then ALL
# About 5.5 h (two lives side by side ~2.3 h; then generation 1's life and tests ~3 h, generation 0's tests meanwhile),
# against about 6.5 h for S2 then S3. It needs a box with >= 128 cores and >= 250 GB of memory (up to ~1,400 simulators
# at once); run_queue_cw5_next.sh falls back to S2 alone on a smaller box.
#   bash scripts/run_queue_cw5_all.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env                    # W&B's key, set on the box only (never in the repo)
PY=/venv/main/bin/python
R=results; G0=$R/cw_life5_g0; G1=$R/cw_life5_g1; INV=$R/cw_life5_inv
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
BODY='{"delta0": 0.001, "k_m": 0.000665, "k_t": 0.0001, "phi_comfort": 1.67, "phi_ref": 1.67, "k_w": 0.0008}'
BT='{"pushing": {"k_f": 0.00335}, "picking": {"k_f": 0.0676}}'      # picking breaks even at success 0.03 (OBS 5.121)
SB=P0,P6,P8,P9,P11
log "S2+S3: generation 0, the invulnerable control, then generation 1"
( $PY scripts/wb_stream.py --name S2S3 --until $R/cw_stage_ALL.done $G0 $G1 $INV > $R/wb_stream_S2S3.txt 2>&1 & )

chain_d() {                                               # the falsifier (math/17 §5 D)
  $PY scripts/cw_life5.py --tasks pushing,picking --out $INV --caregiver answer --body "$BODY" --body_task "$BT" \
      --invulnerable --mind_pushing "$B" --mind_picking "$MK" > $R/cw_life5_inv_stdout.txt 2>&1 \
    && mark inv_life || { log "inv life FAILED"; return; }
  local T="$PY scripts/cw_test5.py --life $INV"
  ( $T --task pushing --mind "$B" --arms emotion --tag _emotion > $INV/t_push_emotion.txt 2>&1 && \
    $T --task pushing --mind "$B" --arms z_mean --protocols $SB --tag _zmean --zref_from $INV/test5_pushing_emotion.json \
       > $INV/t_push_zmean.txt 2>&1 && mark tinv_push ) &
  ( $T --task picking --mind "$MK" --arms emotion --tag _emotion > $INV/t_pick_emotion.txt 2>&1 && mark tinv_pick ) &
  wait
}

chain_t0() {                                              # generation 0's tests (as run_queue_cw5_s2.sh)
  local T="$PY scripts/cw_test5.py --life $G0"
  ( $T --task pushing --mind "$B" --arms emotion --tag _emotion > $G0/t_push_emotion.txt 2>&1 && \
    $T --task pushing --mind "$B" --arms z_mean --protocols $SB --tag _zmean --zref_from $G0/test5_pushing_emotion.json \
       > $G0/t_push_zmean.txt 2>&1 && mark t_push_a ) &
  ( $T --task pushing --mind "$B" --arms fixed --tag _fixed > $G0/t_push_fixed.txt 2>&1 && mark t_push_fixed ) &
  ( $T --task pushing --mind "$B" --arms z_shuffle,memory_off,link_off --protocols $SB --tag _lesions \
       > $G0/t_push_lesions.txt 2>&1 && mark t_push_lesions ) &
  ( $T --task picking --mind "$MK" --arms emotion --tag _emotion > $G0/t_pick_emotion.txt 2>&1 && mark t_pick_emotion ) &
  ( $T --task picking --mind "$MK" --arms fixed --tag _fixed > $G0/t_pick_fixed.txt 2>&1 && mark t_pick_fixed ) &
  ( $T --task picking --mind "$MK" --arms memory_off --tag _memoff > $G0/t_pick_memoff.txt 2>&1 && mark t_pick_memoff ) &
  ( $PY scripts/cw_pick_diag5.py --life $G0 --mind "$MK" > $G0/pick_diag5.txt 2>&1 && mark pick_diag5 ) &
  wait
  $PY scripts/report_mu4.py --life $G0 --out $G0/report.txt > /dev/null 2>&1 || log "report FAILED"
  local RO="$PY scripts/cw_rollouts5.py --life $G0"
  for pk in first gap; do
    $RO --task pushing --mind "$B" --protocols P0,P6,P11 --pick $pk >> $G0/rollouts.txt 2>&1 || log "rollouts pushing $pk FAILED"
  done
  $RO --task picking --mind "$MK" --protocols P5,P7 --pick gap >> $G0/rollouts.txt 2>&1 || log "rollouts picking FAILED"
  mark S2
}

chain_g1() {                                              # generation 1, raised by the grown generation 0
  $PY scripts/cw_life5.py --tasks pushing,picking --out $G1 --caregiver answer --body "$BODY" --body_task "$BT" \
      --parent $G0 --track_every 1 --mind_pushing "$B" --mind_picking "$MK" > $R/cw_life5_g1_stdout.txt 2>&1 \
    && mark g1_life || { log "g1 life FAILED"; return; }
  local T="$PY scripts/cw_test5.py --life $G1"
  ( $T --task pushing --mind "$B" --arms emotion --tag _emotion > $G1/t_push_emotion.txt 2>&1 && mark t1_push ) &
  ( $T --task picking --mind "$MK" --arms emotion --tag _emotion > $G1/t_pick_emotion.txt 2>&1 && mark t1_pick ) &
  wait
}

chain_d &
$PY scripts/cw_life5.py --tasks pushing,picking --out $G0 --caregiver answer --body "$BODY" --body_task "$BT" \
    --mind_pushing "$B" --mind_picking "$MK" > $R/cw_life5_g0_stdout.txt 2>&1 && mark g0_life \
  || { log "g0 life FAILED: generation 1 and the tests cannot run"; wait; mark S2; mark S3; mark ALL; exit 1; }
chain_t0 &
chain_g1 &
wait
for L in $G1 $INV; do
  [ -f $L/mind4.pt ] && { $PY scripts/report_mu4.py --life $L --compare $G0 --out $L/report.txt > /dev/null 2>&1 \
                          || log "report $L FAILED"; }
done
mark S3
mark ALL
