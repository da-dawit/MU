#!/usr/bin/env bash
# The published meta-RL baselines on ML45, re-run by us: MAML-TRPO and RL2 from Meta-World+'s own code and settings
# (McLean et al. 2025; github.com/rainx0r/metaworld-algorithms, the commit written to results/baselines/commit.txt),
# 90M steps each on Meta-World's ML45, evaluated by the benchmark's meta-test protocol (10 adaptation episodes, then 3
# evaluation episodes per goal). On a box with a GPU (jax[cuda13]: a driver for CUDA 13); from "Step 1".
#   bash scripts/run_baselines_mw.sh install                  # clone, Python 3.12 venv, jax[cuda13]
#   bash scripts/run_baselines_mw.sh trial                    # each algorithm for TRIAL seconds: how fast it goes
#   SEEDS="1 2 3" bash scripts/run_baselines_mw.sh run        # the full runs, all at once
set -u
cd "$(dirname "$0")/.."
B=$HOME/mwalgos; OUT=$PWD/results/baselines; mkdir -p "$OUT"
log() { echo "$(date -u +%H:%M:%S) $*" >> "$OUT/queue.log"; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${MEM:-.12} OMP_NUM_THREADS=1
[ -f ~/.wandb_env ] && . ~/.wandb_env
WB=$(python3 -c "import re; t = open('configs/step1.yaml').read(); print('--track --wandb-project', re.search(r'project: (\S+)', t).group(1), '--wandb-entity', re.search(r'entity: (\S+)', t).group(1))" 2>/dev/null)
EVERY=${EVAL_EVERY:-22500000}   # evaluated 4 times (22.5M steps apart) instead of 20: the protocol's numbers are the
                                # last evaluation's
case "${1:-}" in
install)
  [ -d $B ] || git clone -q https://github.com/rainx0r/metaworld-algorithms $B
  ( cd $B && git rev-parse HEAD > "$OUT/commit.txt" && uv venv -q --python 3.12 .venv \
      && uv pip install -q --python .venv/bin/python -e ".[cuda13]" ) > "$OUT/install.log" 2>&1 \
    && $B/.venv/bin/python -c "import jax, metaworld; print(jax.devices())" >> "$OUT/install.log" 2>&1 \
    && log "installed $(cat $OUT/commit.txt)" || log "install FAILED"
  ;;
trial)
  for a in rl2 maml_trpo; do
    ( cd $B && timeout ${TRIAL:-300} .venv/bin/python examples/meta_learning/${a}_ml45.py --seed 1 \
        --data-dir "$OUT/trial_$a" > "$OUT/trial_$a.log" 2>&1 ) &
  done
  wait; log "trial done (${TRIAL:-300} s each)"
  ;;
run)
  for s in ${SEEDS:-1 2 3}; do
    for a in rl2 maml_trpo; do
      ( cd $B && nice -n ${NICE:-10} .venv/bin/python examples/meta_learning/${a}_ml45.py --seed $s \
          --data-dir "$OUT/${a}_s$s" --evaluation-frequency $EVERY $WB > "$OUT/${a}_s$s.log" 2>&1 \
          && log "$a seed $s done" || log "$a seed $s FAILED" ) &
    done
  done
  log "running: seeds ${SEEDS:-1 2 3}"; wait; touch "$OUT/done"; log "all done"
  ;;
*) echo "usage: run_baselines_mw.sh install|trial|run"; exit 1;;
esac
