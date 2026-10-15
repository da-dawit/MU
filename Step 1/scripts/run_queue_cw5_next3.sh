#!/usr/bin/env bash
# OBS 5.147 (on Dawit's yes), about 3 hours of wall-clock in four slots:
#   1  the shift effect settled: 50 more shifted episodes per space-B protocol (seeds 50-99) for emotion and z_mean on
#      the S2 mind, to pool with the first 50 (OBS 5.146: +0.054, CI just over 0)
#   2  the corrected generation 0 (cw_life5_g0x): only the call's heads refit, its cost exact and gated (refit seed 2,
#      named before its tests), through S2's core tests at 50 episodes: emotion on 12 protocols, then z_mean on space
#      B. The arms that never read the heads (fixed, always-deepest, rule) carry over from cw_life5_g0s.
#   3  stacking2's z_mean: is its gain over fixed a constant setting too?
#   bash scripts/run_queue_cw5_next3.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env                    # W&B's key, set on the box only (never in the repo)
PY=/venv/main/bin/python
R=results; L=$R/cw_life5_g0s; X=$R/cw_life5_g0x; mkdir -p $X
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5|cw_pick_diag5)\.py'; }
slot() { sleep 45; while [ "$(heavy)" -ge 4 ]; do sleep 30; done; }     # at most four heavy processes (OBS 5.141)
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
SB=P0,P6,P8,P9,P11
cp $R/cw_exact5/x_social_s2/mind4.pt $X/ || { log "next3: no refit mind x_social_s2"; exit 1; }
for f in model.pt memory_caregiver.pkl lives.npz history.json log.txt; do cp $R/cw_life5_g0/$f $X/; done
for f in test5_pushing_fixed.json test5_pushing_fixeddeep.json test5_pushing_rule.json test5_picking_fixed.json \
         test5_picking_rule.json; do [ -f $L/$f ] && cp $L/$f $X/; done
( $PY scripts/wb_stream.py --name next3 --until $R/cw_stage_next3.done $L $X > $R/wb_stream_next3.txt 2>&1 & )
log "next3: the shift effect settled; the corrected generation 0 (cw_life5_g0x); stacking2's z_mean"
ts() { $PY scripts/cw_test5.py --life $L --task pushing --mind "$B" --final 50 --seed_from 50 --protocols $SB --shift_p 1.0 "$@"; }
tx() { $PY scripts/cw_test5.py --life $X --task pushing --mind "$B" --final 50 "$@"; }
slot; ( tx --arms emotion --tag _emotion > $X/t_push_emotion.txt 2>&1 && \
        tx --arms z_mean --protocols $SB --tag _zmean --zref_from $X/test5_pushing_emotion.json > $X/t_push_zmean.txt 2>&1 \
        && mark gx_push ) &
slot; ( ts --arms emotion --tag _shift2_emotion > $L/t_shift2_emotion.txt 2>&1 && mark sh2_emotion ) &
slot; ( ts --arms z_mean --tag _shift2_zmean --zref_from $L/test5_pushing_emotion.json > $L/t_shift2_zmean.txt 2>&1 && mark sh2_zmean ) &
slot; ( $PY scripts/cw_test5.py --life $L --task stacking2 --mind "$B" --final 50 --arms z_mean --tag _zmean \
          --zref_from $L/test5_stacking2_emotion.json > $L/t_stack_zmean.txt 2>&1 && mark st_zmean ) &
sleep 60; while [ "$(heavy)" -gt 0 ]; do sleep 60; done
$PY scripts/report_mu4.py --life $X --out $X/report.txt > /dev/null 2>&1 || log "next3: report g0x FAILED"
mark next3
mark NEXT
