#!/usr/bin/env bash
# The fair comparison (OBS 5.215, pre-registered): RL2 and MAML-TRPO re-trained with Meta-World+'s own code
# (metaworld-algorithms at e6a4738, the paper's; their Meta-World), three seeds each, evaluated at 22.5M and 45M steps
# by Meta-World's meta-test counted per goal, and with MU's repeat beside it (scripts/baseline_fair_eval.py; per-goal
# records in results/baselines_fair/fair_<algo>_s<seed>.jsonl). On a box with a GPU, from "Step 1":
#   bash scripts/run_baselines_fair.sh install      # clone at e6a4738; their uv.lock exactly (jax[cuda12])
#   bash scripts/run_baselines_fair.sh smoke        # one short run of each: the evaluation runs end to end
#   bash scripts/run_baselines_fair.sh run          # SEEDS (default "1 2 3") x {rl2, maml_trpo}, all at once
# GPU memory per run: MEM_RL2 (default .12) and MEM_MAML (default .30) of the GPU (MAML-TRPO needed about 18 GB).
set -u
cd "$(dirname "$0")/.."
STEP1=$PWD; B=${BASE_DIR:-$HOME/mwalgos_paper}; OUT=$PWD/results/baselines_fair; mkdir -p "$OUT"
log() { echo "$(date -u +%H:%M:%S) $*" >> "$OUT/queue.log"; }
export OMP_NUM_THREADS=1 PYTHONPATH=$B
[ -f ~/.wandb_env ] && . ~/.wandb_env
WB=$(python3 -c "import re; t = open('configs/step1.yaml').read(); print('--track --wandb-project', re.search(r'project: (\S+)', t).group(1), '--wandb-entity', re.search(r'entity: (\S+)', t).group(1))" 2>/dev/null)
EVERY=${EVAL_EVERY:-22500000}
make_examples() {   # their example scripts, with the total steps set (TOTAL, default 45M) and checkpoints off
  mkdir -p $B/examples/meta_learning_fair
  for a in rl2 maml_trpo; do
    sed -e "s/total_steps=int(2_000_000 \* num_tasks)/total_steps=int(${TOTAL:-45_000_000})/" -e "s/checkpoint=True/checkpoint=False/" \
        $B/examples/meta_learning/${a}_ml45.py > $B/examples/meta_learning_fair/${a}_ml45.py
    grep -q "total_steps=int(${TOTAL:-45_000_000})" $B/examples/meta_learning_fair/${a}_ml45.py || { log "could not set total steps for $a"; exit 1; }
  done
}
case "${1:-}" in
install)
  [ -d $B ] || git clone -q https://github.com/rainx0r/metaworld-algorithms $B
  ( cd $B && git checkout -q e6a4738 && git rev-parse HEAD > "$OUT/commit.txt" && rm -rf .venv \
      && uv sync -q --frozen --python 3.12 --extra cuda12 ) > "$OUT/install.log" 2>&1 \
    && $B/.venv/bin/python -c "import jax, metaworld, metaworld_algorithms; print(jax.devices())" >> "$OUT/install.log" 2>&1 \
    && log "installed $(cat "$OUT/commit.txt")" || log "install FAILED"
  ;;
smoke)      # one short run each (2 iterations, then an evaluation of 1 goal-batch): the code runs end to end
  TOTAL=900_000 make_examples
  for a in rl2 maml_trpo; do
    mem=$([ $a = maml_trpo ] && echo ${MEM_MAML:-.30} || echo ${MEM_RL2:-.12})
    ( cd $B && XLA_PYTHON_CLIENT_MEM_FRACTION=$mem .venv/bin/python $STEP1/scripts/baseline_fair_eval.py --algo $a \
        --examples examples/meta_learning_fair --log "$OUT/smoke_$a.jsonl" -- --seed 1 --data-dir "$OUT/smoke_$a" \
        --evaluation-frequency 450000 > "$OUT/smoke_$a.log" 2>&1; echo "exit $?" >> "$OUT/smoke_$a.log" ) &
  done
  wait; log "smoke: $(grep -h '^exit' "$OUT"/smoke_*.log | tr '\n' ' '); $(grep -h 'per-goal evaluation' "$OUT"/smoke_*.log | head -2 | tr '\n' ' ')"
  ;;
run)
  make_examples
  for s in ${SEEDS:-1 2 3}; do
    for a in rl2 maml_trpo; do
      mem=$([ $a = maml_trpo ] && echo ${MEM_MAML:-.30} || echo ${MEM_RL2:-.12})
      ( cd $B && XLA_PYTHON_CLIENT_MEM_FRACTION=$mem nice -n ${NICE:-5} .venv/bin/python $STEP1/scripts/baseline_fair_eval.py \
          --algo $a --examples examples/meta_learning_fair --log "$OUT/fair_${a}_s$s.jsonl" -- --seed $s \
          --data-dir "$OUT/${a}_s$s" --evaluation-frequency $EVERY $WB > "$OUT/${a}_s$s.log" 2>&1 \
          && log "$a seed $s done" || log "$a seed $s FAILED" ) &
    done
  done
  log "running: seeds ${SEEDS:-1 2 3}, ${TOTAL:-45_000_000} steps, evaluated every $EVERY"; wait; touch "$OUT/done"; log "all done"
  ;;
*) echo "usage: run_baselines_fair.sh install|smoke|run"; exit 1;;
esac
