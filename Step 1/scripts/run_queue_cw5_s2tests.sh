#!/usr/bin/env bash
# S2's tests on a generation 0 that has already lived (OBS 5.133), then S3: what run_queue_cw5_s2.sh does after its life.
#   bash scripts/run_queue_cw5_s2tests.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; L=$R/cw_life5_g0
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
SB=P0,P6,P8,P9,P11
[ -f $L/mind4.pt ] || { log "S2 tests: generation 0 has not lived"; exit 1; }
log "S2 tests on generation 0 started"
pgrep -f "wb_stream.py --name S2 " > /dev/null || ( $PY scripts/wb_stream.py --name S2 --until $R/cw_stage_S2.done $L \
    > $R/wb_stream_S2.txt 2>&1 & )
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
wait
$PY scripts/report_mu4.py --life $L --out $L/report.txt > /dev/null 2>&1 || log "report FAILED"
RO="$PY scripts/cw_rollouts5.py --life $L"                 # rollout GIFs: fixed | emotion on the same worlds
for pk in first gap; do
  $RO --task pushing --mind "$B" --protocols P0,P6,P11 --pick $pk >> $L/rollouts.txt 2>&1 || log "rollouts pushing $pk FAILED"
done
$RO --task picking --mind "$MK" --protocols P5,P7 --pick gap >> $L/rollouts.txt 2>&1 || log "rollouts picking FAILED"
mark S2
bash scripts/run_queue_cw5_s3.sh
mark NEXT
