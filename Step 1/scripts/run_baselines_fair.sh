#!/usr/bin/env bash
# The fair comparison (OBS 5.215, pre-registered): RL2 and MAML-TRPO re-trained with Meta-World+'s own code
# (metaworld-algorithms at e6a4738, the paper's; their Meta-World), three seeds each, evaluated at 22.5M and 45M steps
# by Meta-World's meta-test counted per goal, and with MU's repeat beside it (scripts/baseline_fair_eval.py; per-goal
# records in results/baselines_fair/fair_<algo>_s<seed>.jsonl). On a box with a GPU, from "Step 1":
#   bash scripts/run_baselines_fair.sh install      # clone at e6a4738; their uv.lock exactly (jax[cuda12])
#   bash scripts/run_baselines_fair.sh smoke        # one short run of each: the evaluation runs end to end
#   bash scripts/run_baselines_fair.sh run          # SEEDS (default "1 2 3") x ALGOS (rl2 maml_trpo), in waves that
#                                                   # fit the GPU (NEED_MAML 18 GB, NEED_RL2 6 GB a run), seed 1 first
set -u
cd "$(dirname "$0")/.."
STEP1=$PWD; B=${BASE_DIR:-$HOME/mwalgos_paper}; OUT=$PWD/results/baselines_fair; mkdir -p "$OUT"
log() { echo "$(date -u +%H:%M:%S) $*" >> "$OUT/queue.log"; }
export OMP_NUM_THREADS=1 PYTHONPATH=$B
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" TF_NUM_INTRAOP_THREADS=1 \
       TF_NUM_INTEROP_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # (few threads a run: six runs of JAX sized
                                                                        # their pools to every CPU and the box of
                                                                        # 2026-10-27 ran out of processes, SSH with it)
[ -f ~/.wandb_env ] && . ~/.wandb_env
WB=$(python3 -c "import re; t = open('configs/step1.yaml').read(); print('--track --wandb-project', re.search(r'project: (\S+)', t).group(1), '--wandb-entity', re.search(r'entity: (\S+)', t).group(1))" 2>/dev/null)
EVERY=${EVAL_EVERY:-22500000}
make_examples() {   # their example scripts, with the total steps set (TOTAL, default 45M) and checkpoints off
  mkdir -p $B/examples/meta_learning_fair
  for a in rl2 maml_trpo; do
    sed -e "s/total_steps=int(2_000_000 \* num_tasks)/total_steps=int(${TOTAL:-23_000_000})/" -e "s/checkpoint=True/checkpoint=False/" \
        $B/examples/meta_learning/${a}_ml45.py > $B/examples/meta_learning_fair/${a}_ml45.py
    grep -q "total_steps=int(${TOTAL:-23_000_000})" $B/examples/meta_learning_fair/${a}_ml45.py || { log "could not set total steps for $a"; exit 1; }
  done
}
case "${1:-}" in
install)    # (no uv cache: a box's disk may be 16 GB)
  [ -d $B ] || git clone -q https://github.com/rainx0r/metaworld-algorithms $B
  ( cd $B && git checkout -q e6a4738 && git rev-parse HEAD > "$OUT/commit.txt" && rm -rf .venv \
      && UV_NO_CACHE=1 uv sync -q --frozen --python 3.12 --extra cuda12 ) > "$OUT/install.log" 2>&1 \
    && $B/.venv/bin/python -c "import jax, metaworld, metaworld_algorithms; print(jax.devices())" >> "$OUT/install.log" 2>&1 \
    && log "installed $(cat "$OUT/commit.txt")" || log "install FAILED"
  ;;
smoke)      # one short run each, one after the other (2 iterations, then an evaluation): the code runs end to end
  TOTAL=900_000 make_examples
  TOT=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1); TOT=$(( ${TOT:-24000} / 1024 ))
  for a in rl2 maml_trpo; do
    n=$([ $a = maml_trpo ] && echo ${NEED_MAML:-18} || echo ${NEED_RL2:-6}); frac=$(python3 -c "print(min(0.9, $n / $TOT + 0.02))")
    ( cd $B && XLA_PYTHON_CLIENT_MEM_FRACTION=$frac .venv/bin/python "$STEP1/scripts/baseline_fair_eval.py" --algo $a \
        --examples examples/meta_learning_fair --log "$OUT/smoke_$a.jsonl" -- --seed 1 --data-dir "$OUT/smoke_$a" \
        --evaluation-frequency 450000 > "$OUT/smoke_$a.log" 2>&1; echo "exit $?" >> "$OUT/smoke_$a.log" )
  done
  log "smoke: $(grep -h '^exit' "$OUT"/smoke_rl2.log "$OUT"/smoke_maml_trpo.log | tr '\n' ' '); $(grep -h 'per-goal evaluation' "$OUT"/smoke_*.log | head -2 | tr '\n' ' ')"
  ;;
run)        # in waves that fit the GPU: MAML-TRPO needs about NEED_MAML GB, RL2 about NEED_RL2 GB (seed 1 of both first)
  make_examples
  TOT=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1); TOT=${TOT:-24000}
  TOT=$(( TOT / 1024 ))                                                    # (GB)
  need() { [ $1 = maml_trpo ] && echo ${NEED_MAML:-22} || echo ${NEED_RL2:-6}; }   # (MAML-TRPO's outer step
                                                   # takes one 21 GB block: alone on a 24 GB card)
  if [ "${ONDEMAND:-0}" = 1 ]; then                       # the GPU's memory taken as needed, not reserved up front:
    export XLA_PYTHON_CLIENT_PREALLOCATE=false             # every run at once on one card (their real use is small;
  fi                                                       # NEED_* then set how many start together)
  todo=""; for s in ${SEEDS:-1 2 3}; do for a in ${ALGOS:-rl2 maml_trpo}; do todo="$todo $a:$s"; done; done   # (ALGOS:
                                                                  # one algorithm on its own box)
  log "running: ${TOTAL:-23_000_000} steps each (evaluated at 22.5M: an evaluation needs the step count to reach it), evaluated every $EVERY, GPU ${TOT} GB, runs:$todo"
  used=0; running=""                                      # (running: "algo:seed=pid" entries; plain strings,
  while [ -n "$todo" ] || [ -n "${running// /}" ]; do     # an empty associative array is unset under set -u in
    still=""                                              # older bash)
    for e in $running; do                                 # finished runs free their memory
      k=${e%%=*}; p=${e##*=}
      if kill -0 $p 2>/dev/null; then still="$still $e"; else used=$(( used - $(need ${k%%:*}) )); fi
    done
    running=$still
    for job in $todo; do
      a=${job%%:*}; s=${job##*:}; n=$(need $a)
      if [ $(( used + n )) -le $(( TOT * 9 / 10 )) ] || [ -z "${running// /}" ]; then
        frac=$(python3 -c "print(min(0.9, $n / $TOT + 0.02))"); [ "${ONDEMAND:-0}" = 1 ] && frac=0.9   # (a cap only)
        ( cd $B && XLA_PYTHON_CLIENT_MEM_FRACTION=$frac nice -n ${NICE:-5} .venv/bin/python "$STEP1/scripts/baseline_fair_eval.py" \
            --algo $a --examples examples/meta_learning_fair --log "$OUT/fair_${a}_s$s.jsonl" -- --seed $s \
            --data-dir "$OUT/${a}_s$s" --evaluation-frequency $EVERY $WB > "$OUT/${a}_s$s.log" 2>&1 \
            && log "$a seed $s done" || log "$a seed $s FAILED" ) &
        running="$running $job=$!"; used=$(( used + n )); todo=$(echo $todo | tr ' ' '\n' | grep -vx "$job" | tr '\n' ' ')
        log "started $a seed $s ($n GB of the GPU's $TOT)"
      fi
    done
    [ -n "$todo" ] || [ -n "${running// /}" ] && sleep ${POLL:-60}
  done
  touch "$OUT/done"; log "all done"
  ;;
*) echo "usage: run_baselines_fair.sh install|smoke|run"; exit 1;;
esac
