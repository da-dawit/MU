#!/usr/bin/env bash
# OBS 5.142: S2's emotion tests on a refit generation 0 that passed its 16-robot check (the gate of
# run_queue_cw5_social*.sh), placed into free slots (at most four heavy processes, beside the rule and fixed arms of
# run_queue_cw5_indep.sh); its report and rollouts; then S3, raised by it.
#   bash scripts/run_queue_cw5_s2refit.sh results/cw_life5_g0s            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env                    # W&B's key, set on the box only (never in the repo)
PY=/venv/main/bin/python
R=results; L=${1:?the refit generation 0}; LS=$R/cw_life5_g0s
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5)\.py'; }
slot() { sleep 45; while [ "$(heavy)" -ge 4 ]; do sleep 30; done; }     # at most four heavy processes (OBS 5.141)
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
SB=P0,P6,P8,P9,P11
[ -f $L/mind4.pt ] || { log "s2refit: no refit mind in $L"; exit 1; }
pgrep -f "^/venv/main/bin/python scripts/wb_stream.py .*--until $R/cw_stage_S2.done $L" > /dev/null || \
  ( $PY scripts/wb_stream.py --name S2refit --until $R/cw_stage_S2.done $L > $R/wb_stream_S2refit.txt 2>&1 & )
log "s2refit: S2's emotion tests on $L"
T="$PY scripts/cw_test5.py --life $L"
slot; ( $T --task pushing --mind "$B" --arms emotion --tag _emotion > $L/t_push_emotion.txt 2>&1 && \
        $T --task pushing --mind "$B" --arms z_mean --protocols $SB --tag _zmean --zref_from $L/test5_pushing_emotion.json \
           > $L/t_push_zmean.txt 2>&1 && mark tr_push_a ) &
slot; ( $T --task pushing --mind "$B" --arms z_shuffle,memory_off,link_off --protocols $SB --tag _lesions \
           > $L/t_push_lesions.txt 2>&1 && mark tr_push_lesions ) &
slot; ( $T --task picking --mind "$MK" --arms emotion --final 50 --tag _emotion > $L/t_pick_emotion.txt 2>&1 && mark tr_pick ) &
sleep 60; while pgrep -f '^/venv/main/bin/python scripts/cw_test5.py' > /dev/null; do sleep 60; done   # all tests
if [ "$L" != "$LS" ]; then
  for f in test5_pushing_rule.json test5_picking_rule.json test5_picking_fixed.json; do [ -f $LS/$f ] && cp $LS/$f $L/; done
fi
$PY scripts/report_mu4.py --life $L --out $L/report.txt > /dev/null 2>&1 || log "report FAILED"
RO="$PY scripts/cw_rollouts5.py --life $L"
for pk in first gap; do
  $RO --task pushing --mind "$B" --protocols P0,P6,P11 --pick $pk >> $L/rollouts.txt 2>&1 || log "rollouts pushing $pk FAILED"
done
mark S2
G0=$L bash scripts/run_queue_cw5_s3.sh
mark NEXT
