#!/usr/bin/env bash
# OBS 5.145: a call's certain cost counted exactly, what it brings gated by someone being there, judged at 10 steps.
# Generation 0 refit three ways each (only the call's heads; every head), three seeds, every refit checked on 16 robots
# (pushing P0, P8). Does any fit still pay for calls no one hears, and how much does the rest move? One slot at a time.
#   bash scripts/run_queue_cw5_exact.sh            (on the box, from "Step 1"; about 40 minutes of one slot)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env                    # W&B's key, set on the box only (never in the repo)
PY=/venv/main/bin/python
R=results; L0=$R/cw_life5_g0; OUT=$R/cw_exact5; mkdir -p $OUT
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5|cw_pick_diag5)\.py'; }
slot() { sleep 45; while [ "$(heavy)" -ge 4 ]; do sleep 30; done; }     # at most four heavy processes (OBS 5.141)
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
( $PY scripts/wb_stream.py --name exact5 --until $R/cw_stage_exact5.done $OUT > $R/wb_stream_exact5.txt 2>&1 & )
log "exact5: refits with the call's cost exact (social only; all heads), three seeds each"
for fac in social all; do
  for seed in 1 2 3; do
    D=$OUT/x_${fac}_s${seed}
    slot
    $PY scripts/refit_heads5.py --life $L0 --out $D --factors $fac --eff_kc 0.03 --seed $seed > $OUT/x_${fac}_s${seed}.refit.txt 2>&1 \
      || { log "exact5: refit $D FAILED"; continue; }
    $PY scripts/diag_test5.py --life $D --task pushing --mind "$B" --arms emotion --protocols P0,P8 --final 16 \
      > $D/diag_test5.txt 2>&1 || log "exact5: diag $D FAILED"
    rm -f $D/lives.npz $D/model.pt $D/test5_*.json
  done
done
mark exact5
