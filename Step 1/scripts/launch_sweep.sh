#!/usr/bin/env bash
# Launch the Step 1 sweep as parallel (arm, seed) processes on one GPU box.
# Usage: bash "Step 1/scripts/launch_sweep.sh" [PARALLEL=6] [DEVICE=cuda] [OUT=results/sweep1]
# Arms and seeds are edited below. Each process is resumable; re-running skips finished runs.
set -euo pipefail
PARALLEL="${1:-6}"; DEVICE="${2:-cuda}"; OUT="${3:-results/sweep1}"
ARMS=(all_pressures no_vulnerability vanilla_ppo telemetry_parent)
SEEDS=(0 1 2 3 4)
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"
if [ -x /venv/main/bin/python ]; then PYBIN=/venv/main/bin/python; else PYBIN=python; fi
export OMP_NUM_THREADS=2
mkdir -p "$OUT/logs"
jobs=()
for a in "${ARMS[@]}"; do for s in "${SEEDS[@]}"; do jobs+=("$a $s"); done; done
export PYBIN
printf '%s\n' "${jobs[@]}" | xargs -P "$PARALLEL" -L 1 bash -c '
  a=$0; s=$1
  $PYBIN scripts/run_sweep.py --arms "$a" --seeds "$s" --device '"$DEVICE"' --threads 2 --out '"$OUT"' --probes \
      > '"$OUT"'/logs/${a}_seed${s}.log 2>&1
  echo "[finished] $a seed $s"
'
# final pass: probes + aggregate over everything (fast; skips finished runs)
$PYBIN scripts/run_sweep.py --arms "${ARMS[@]}" --seeds "${SEEDS[@]}" --device "$DEVICE" --threads 4 --out "$OUT" --probes
echo "aggregate at $OUT/aggregate.json"
