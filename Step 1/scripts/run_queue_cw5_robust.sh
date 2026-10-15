#!/usr/bin/env bash
# OBS 5.142: how far a refit moves the grown mind's behaviour at test, with and without bootstrapped heads: three refit
# seeds each, every refit checked on 16 robots (pushing P0, P8; the tests' own seeds). One slot at a time (at most four
# heavy processes beside the S2 tests). About 30 minutes of one slot.
#   bash scripts/run_queue_cw5_robust.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env                    # W&B's key, set on the box only (never in the repo)
PY=/venv/main/bin/python
R=results; L0=$R/cw_life5_g0; OUT=$R/cw_robust5; mkdir -p $OUT
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|diag_test5|cw_life5|refit_heads5)\.py'; }
slot() { sleep 45; while [ "$(heavy)" -ge 4 ]; do sleep 30; done; }     # at most four heavy processes (OBS 5.141)
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
( $PY scripts/wb_stream.py --name robust5 --until $R/cw_stage_robust5.done $OUT > $R/wb_stream_robust5.txt 2>&1 & )
log "robust5: refit seeds, with and without bootstrapped heads"
for boot in 0 1; do
  for seed in 1 2 3; do
    D=$OUT/b${boot}_s${seed}
    slot
    $PY scripts/refit_heads5.py --life $L0 --out $D --factors all --boot $boot --seed $seed > $OUT/b${boot}_s${seed}.refit.txt 2>&1 \
      || { log "robust5: refit $D FAILED"; continue; }
    $PY scripts/diag_test5.py --life $D --task pushing --mind "$B" --arms emotion --protocols P0,P8 --final 16 \
      > $D/diag_test5.txt 2>&1 || log "robust5: diag $D FAILED"
    rm -f $D/lives.npz $D/model.pt $D/test5_*.json        # copies of generation 0's (the watcher would pull them again)
  done
done
mark robust5
