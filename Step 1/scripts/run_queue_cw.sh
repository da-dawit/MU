#!/usr/bin/env bash
# CausalWorld queue for one box (OBS 5.95). Three tracks run in parallel; every stage leaves results/cw_stage_<name>.done
# so that the Mac's scripts/watch_cw.sh pulls the results the moment each stage ends.
#   A. pushing: relearn v2.1 exactly (OBS 5.87), then the registered v2.2 test (OBS 5.93) as four parallel arm jobs,
#      then the probe and rollout films with v2.2's acting
#   B. pushing v2.3: learning WITH v2.2's acting (8 practice rounds), then its own test (MU, 200 episodes per protocol)
#   C. picking: relearn with the grasp reflex, then the diagnosis (scripts/cw_pick_diag.py)
#   bash scripts/run_queue_cw.sh          (on the box, from "Step 1"; see scripts/launch_cw.sh)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=/venv/main/bin/python
R=results; mkdir -p $R
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
MIND22='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02}'

log "queue start"
[ -x /tmp/cw38/bin/python ] || bash scripts/check_causalworld.sh > $R/cw_setup.log 2>&1
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/cw_setup.log 2>&1
/tmp/cw38/bin/python -c "import causal_world" || { log "CausalWorld setup FAILED"; exit 1; }
mark setup

(   # A
  [ -f $R/cw_mu2/model.pt ] || $PY scripts/cw_run2.py --out $R/cw_mu2 --split 1 --learn_only 1 > $R/cw_mu2_stdout.txt 2>&1
  mark A_learn
  for arm in "MU" "MU without feel" "MU without emotion" "MU without imagined approach"; do
    d="$R/cw_v22_$(echo "$arm" | tr -d ' ' | tr 'A-Z' 'a-z')"; mkdir -p "$d"; cp $R/cw_mu2/model.pt "$d/"
    $PY scripts/cw_run2.py --out "$d" --split 1 --eval_only 1 --final 200 --ablate 100 --arms "$arm" --mind "$MIND22" \
        > "$d/stdout.txt" 2>&1 &
  done
  wait
  mark A_test
  $PY scripts/cw_probe.py --model $R/cw_mu2/model.pt --n 128 --mind "$MIND22" --out $R/cw_mu2/probe_v22.json \
      > $R/cw_mu2/probe_stdout.txt 2>&1
  $PY scripts/cw_rollouts2.py --model $R/cw_mu2/model.pt --out $R/cw_mu2/rollouts --mind "$MIND22" \
      > $R/cw_mu2/rollouts_stdout.txt 2>&1
  mark A_extra
) &

(   # B
  $PY scripts/cw_run2.py --out $R/cw_v23 --split 1 --practice 8 --final 200 --ablate 0 --mind "$MIND22" \
      > $R/cw_v23_stdout.txt 2>&1
  mark B
) &

(   # C
  $PY scripts/cw_run2.py --task picking --out $R/cw_pick --split 1 --salience 0.5 --unroll 4 --babble hand --reflex 0.2 \
      --learn_only 1 --mind '{"synergy": true, "H": 20}' > $R/cw_pick_stdout.txt 2>&1
  mark C_learn
  $PY scripts/cw_pick_diag.py --model $R/cw_pick/model.pt --out $R/cw_pick/diag.json > $R/cw_pick/diag_stdout.txt 2>&1
  mark C_diag
) &

wait
mark ALL
