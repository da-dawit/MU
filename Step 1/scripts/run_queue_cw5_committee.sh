#!/usr/bin/env bash
# OBS 5.148 (on Dawit's yes), about 1.5 hours of wall-clock:
#   committee  five refits of generation 0's act values (seeds 11-15; every head; the call's cost exact and gated),
#              pooled into one emotion (25 heads, the life's feeling kept): a choice is their mean, not one refit's luck.
#              Gate (16 robots): no calls to an empty room. Then emotion on 12 protocols and z_mean on space B, 50
#              episodes; the head-free arms carry over.
#   one config pushing played with picking's mind settings (MK), emotion and fixed, 50 episodes, on the S2 mind:
#              can one configuration serve both tasks (Dawit: the algorithm must not be tuned per task)?
#   bash scripts/run_queue_cw5_committee.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env                    # W&B's key, set on the box only (never in the repo)
PY=/venv/main/bin/python
R=results; L0=$R/cw_life5_g0; LS=$R/cw_life5_g0s; C=$R/cw_committee; P=$R/cw_life5_g0p; mkdir -p $C
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5|cw_pick_diag5|pool_refits5)\.py'; }
slot() { sleep 45; while [ "$(heavy)" -ge 4 ]; do sleep 30; done; }     # at most four heavy processes (OBS 5.141)
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
SB=P0,P6,P8,P9,P11
( $PY scripts/wb_stream.py --name committee --until $R/cw_stage_committee.done $P $LS > $R/wb_stream_committee.txt 2>&1 & )
log "committee: five refits pooled; one config (pushing with picking's settings)"
tm() { $PY scripts/cw_test5.py --life $LS --task pushing --mind "$MK" --final 50 "$@"; }
slot; ( tm --arms emotion --tag _mk_emotion > $LS/t_mk_emotion.txt 2>&1 && mark mk_emotion ) &
slot; ( tm --arms fixed --tag _mk_fixed > $LS/t_mk_fixed.txt 2>&1 && mark mk_fixed ) &
slot
dirs=""
for seed in 11 12 13 14 15; do
  $PY scripts/refit_heads5.py --life $L0 --out $C/r$seed --factors all --eff_kc 0.03 --seed $seed > $C/r$seed.refit.txt 2>&1 \
    && dirs="$dirs,$C/r$seed" || log "committee: refit $seed FAILED"
done
$PY scripts/pool_refits5.py --life $L0 --refits "${dirs#,}" --out $P --carry $LS > $P.pool.txt 2>&1 || { log "committee: pool FAILED"; mark committee; mark NEXT; exit 1; }
for seed in 11 12 13 14 15; do rm -f $C/r$seed/lives.npz $C/r$seed/model.pt $C/r$seed/test5_*.json; done
$PY scripts/diag_test5.py --life $P --task pushing --mind "$B" --arms emotion --protocols P0,P8 --final 16 > $P/diag_test5.txt 2>&1 || log "committee: diag FAILED"
$PY - "$P/diag_test5_pushing.json" <<'PYEOF' || { log "committee: it pays for calls; stopped"; mark committee; mark NEXT; exit 1; }
import json, sys
r = json.load(open(sys.argv[1]))["emotion"]
spent = max(v["budget"]["calls"] for v in r.values())
print(f"energy spent on calls per robot and episode: {spent:.3f}"); sys.exit(0 if spent < 0.1 else 1)
PYEOF
tp() { $PY scripts/cw_test5.py --life $P --task pushing --mind "$B" --final 50 "$@"; }
( tp --arms emotion --tag _emotion > $P/t_push_emotion.txt 2>&1 && \
  tp --arms z_mean --protocols $SB --tag _zmean --zref_from $P/test5_pushing_emotion.json > $P/t_push_zmean.txt 2>&1 && mark cm_push ) &
sleep 60; while [ "$(heavy)" -gt 0 ]; do sleep 60; done
$PY scripts/report_mu4.py --life $P --out $P/report.txt > /dev/null 2>&1 || log "committee: report FAILED"
mark committee
mark NEXT
