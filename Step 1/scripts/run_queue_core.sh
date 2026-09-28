#!/usr/bin/env bash
# ADR-E44 FOUNDATION (math/12) on one box. Run ON the box from "Step 1".
#   bash scripts/run_queue_e38.sh [PARALLEL=auto] [OUT=results/core]
# Order matters for reading, not for running: the headroom arms (none / fixed / oracle) go first so gate
# G1 can be read before the learned arms finish. All 9 arms x 5 seeds are queued in one pass.
set -uo pipefail
PAR="${1:-auto}"; OUT="${2:-results/core}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log
mkdir -p /tmp/mps /tmp/mps_log "$OUT"
PY=/venv/main/bin/python; [ -x $PY ] || PY=python
nvidia-cuda-mps-control -d 2>/dev/null; sleep 2
if [ "$PAR" = "auto" ]; then
  MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  PAR=$(python3 -c "m=$MEM; print(max(2, min(20, int(m*0.85/5000))))")   # ~4.3 GB peak per 256-env child, more with a watching parent (OBS 5.30)
  echo "GPU has ${MEM} MiB -> running ${PAR} in parallel (~2.8 GB per run)"
fi
CORES=$(nproc)
export OMP_NUM_THREADS=$(python3 -c "print(max(2, min(8, $CORES // max(1,$PAR))))")
echo "$CORES cores / $PAR runs -> OMP_NUM_THREADS=$OMP_NUM_THREADS"
banner() { echo; echo "=================== $* ==================="; date -u; }

# chunk 16 / burn-in 8 measured 1.44x on an A100 at a fixed sample budget (OBS 5.17); reuse, do not re-tune
CFG="$OUT/core.yaml"
$PY - "$CFG" <<'PYEOF'
import sys, yaml
raw = yaml.safe_load(open("configs/step1.yaml"))
raw["child"]["ppo"]["chunk"] = 16; raw["child"]["ppo"]["burn_in"] = 8
open(sys.argv[1], "w").write(yaml.safe_dump(raw))
raw["child"]["plan_max"] = 3; raw["child"]["call"] = {"enabled": True, "cost": 0.03}; raw["child"]["mode"].update(z_dim=8, ema=[1.0, 1.0, 0.3, 0.3, 0.1, 0.1, 0.03, 0.01], noise_std=0.05); raw["world"]["n_novel"] = 1; raw["world"]["shaping"] = True; raw["world"]["inv_switch_prob"] = 0.002
open(sys.argv[1].replace(".yaml", "_unc.yaml"), "w").write(yaml.safe_dump(raw))     # gates with the new paths on
PYEOF

banner "STAGE 1  gates: world bit-exact incl. flips + shaping, uncertainty properties, smoke"
$PY scripts/verify_world.py --config "$CFG" --envs 16 --steps 3000 --skip-calib 2>&1 | grep -E "mismatches|V0_|GATE"
$PY scripts/shaping_gates.py --config "$CFG" --seeds 4 2>&1 | grep -E "GATE|V4 per"
$PY scripts/smoke_test.py --config "${CFG%.yaml}_unc.yaml" --envs 64 --gens 3 --updates 10 --methods emergent --device cuda 2>&1 | grep -E "GATES|SMOKE"

banner "STAGE 2  foundation: core / alone / reset / plain in two worlds"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
{ for w in stable flip; do for a in core plain; do for s in 0 1 2 3 4 5 6; do echo "${a}_$w $s"; done; done;
    for s in 0 1 2 3 4; do echo "core_alone_$w $s"; done; done;
  for s in 0 1 2 3 4; do echo "core_reset_stable $s"; done; } > /tmp/qcore.txt
xargs -P "$PAR" -L 1 bash -c "$PY scripts/run_sweep.py --config $CFG --arms \$0 --seeds \$1 --device cuda --threads 2 --out $OUT/runs --probes > $OUT/\$0_\$1.log 2>&1; echo done \$0 \$1" < /tmp/qcore.txt

banner "DONE — verdicts"
$PY scripts/report_core.py "$OUT/runs" 2>&1 | tee "$OUT/verdict.txt"
# the verdict and every small result file leave the box immediately (OBS 5.23)
$PY scripts/upload_results.py "$OUT" core 2>&1 | tail -2
echo "artifacts under $OUT"
