#!/usr/bin/env bash
# ADR-E53 stage S3 (math/17 §6): two lives side by side, then their protocols.
#   F  generation 1: born fresh, raised by the grown generation-0 MU (it watches, answers looks with its own forecast,
#      and guides with its own hand in both tasks), tracked every round -> results/cw_life5_g1
#   D  the falsifier: generation 0's life with an invulnerable body (no death, no wear, free thinking)
#      -> results/cw_life5_inv
# Same seeds, body constants, caregiver and shifts as S2, so every comparison is paired with generation 0.
#   bash scripts/run_queue_cw5_s3.sh            (on the box, from "Step 1", after S2)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env                    # W&B's key, set on the box only (never in the repo)
PY=/venv/main/bin/python
R=results; G0=${G0:-$R/cw_life5_g0}; G1=$R/cw_life5_g1; INV=$R/cw_life5_inv   # G0: the parent (OBS 5.142: the refit one)
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
BODY='{"delta0": 0.001, "k_m": 0.000665, "k_t": 0.0001, "phi_comfort": 1.67, "phi_ref": 1.67, "k_w": 0.0008}'
BT='{"pushing": {"k_f": 0.00335}, "picking": {"k_f": 0.0676}}'      # picking breaks even at success 0.03 (OBS 5.121)
SB=P0,P6,P8,P9,P11
[ -f $G0/mind4.pt ] || { log "S3 needs generation 0 ($G0)"; mark S3; exit 1; }
log "S3: generation 1 and the invulnerable control started"
( $PY scripts/wb_stream.py --name S3 --until $R/cw_stage_S3.done $G1 $INV > $R/wb_stream_S3.txt 2>&1 & )   # results leave the box
( $PY scripts/cw_life5.py --tasks pushing,picking --out $G1 --caregiver answer --body "$BODY" --body_task "$BT" \
      --parent $G0 --track_every 1 --mind_pushing "$B" --mind_picking "$MK" > $R/cw_life5_g1_stdout.txt 2>&1 \
  && mark g1_life || log "g1 life FAILED"
  T="$PY scripts/cw_test5.py --life $G1 --final 50"         # 50 episodes: deep thinking is slow to test (OBS 5.140)
  [ -f $G1/mind4.pt ] && {
    ( $T --task pushing --mind "$B" --arms emotion --tag _emotion > $G1/t_push_emotion.txt 2>&1 && mark t1_push ) &
    ( $T --task picking --mind "$MK" --arms emotion --tag _emotion > $G1/t_pick_emotion.txt 2>&1 && mark t1_pick ) &
    wait; } ) &
inv_life() {                         # the control needs nothing from generation 0: it may already have lived, or be
  [ -f $INV/mind4.pt ] && return 0   # living now beside it (OBS 5.136): then wait for it rather than live it twice
  if pgrep -f -- "--out $INV " > /dev/null; then
    while pgrep -f -- "--out $INV " > /dev/null; do sleep 30; done
    [ -f $INV/mind4.pt ]; return
  fi
  $PY scripts/cw_life5.py --tasks pushing,picking --out $INV --caregiver answer --body "$BODY" --body_task "$BT" \
      --invulnerable --mind_pushing "$B" --mind_picking "$MK" > $R/cw_life5_inv_stdout.txt 2>&1
}
( inv_life && mark inv_life || log "inv life FAILED"
  T="$PY scripts/cw_test5.py --life $INV"
  [ -f $INV/mind4.pt ] && {
    ( $T --task pushing --mind "$B" --arms emotion --tag _emotion > $INV/t_push_emotion.txt 2>&1 && \
      $T --task pushing --mind "$B" --arms z_mean --protocols $SB --tag _zmean --zref_from $INV/test5_pushing_emotion.json \
         > $INV/t_push_zmean.txt 2>&1 && mark tinv_push ) &
    ( $T --task picking --mind "$MK" --arms emotion --tag _emotion > $INV/t_pick_emotion.txt 2>&1 && mark tinv_pick ) &
    wait; } ) &
wait
for L in $G1 $INV; do
  $PY scripts/report_mu4.py --life $L --compare $G0 --out $L/report.txt > /dev/null 2>&1 || log "report $L FAILED"
done
mark S3
