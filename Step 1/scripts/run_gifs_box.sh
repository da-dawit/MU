#!/usr/bin/env bash
# Rollout GIFs (pictures only), from "Step 1" on a box with CausalWorld: last night's configuration (ADR-E77, tag PGE)
# against tonight's (ADR-E80 with --H 150, tag PGF) on the same test worlds (the first 3 of each protocol, as scored):
# picking P0 (the default), P2 (heavy blocks), P10 (turned goals) for life 0 (strong) and life 2 (weak); pushing P10 and
# P6 for life 0. Then side by side (compose_gifs.py) into results/gifs_night. Env: CWPY.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
CWPY=${CWPY:-/tmp/cw38/bin/python}; PY=${PY:-/venv/main/bin/python}; G=results/gifs; mkdir -p $G/PGE $G/PGF results/gifs_night
E="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25"; F="$E MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1"
run() {   # tag, env, extra args, task, protocols, lives
  CWPY=$CWPY TURN=0 ARM_ENV="$2 CW_GIF_DIR=$G/$1 CW_GIF_EVERY=3" TEST_ARGS="--protocols $5 $3" FINAL=3 TASKS=$4 SEEDS="$6" \
    TAG=$1 OUTD=gifs_runs/$1_$4 CHAINS=2 bash scripts/run_cw_turn_test.sh
}
( run PGE "$E" "" picking P0,P2,P10 "0 2" ) & ( run PGF "$F" "--H 150" picking P0,P2,P10 "0 2" ) &
( run PGE "$E" "" pushing P6,P10 "0" ) & ( run PGF "$F" "--H 150" pushing P6,P10 "0" ) &
wait
$PY scripts/compose_gifs.py $G/PGE PGE $G/PGF PGF results/gifs_night
touch results/gifs_night/done
