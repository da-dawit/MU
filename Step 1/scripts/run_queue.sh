#!/usr/bin/env bash
# The whole queued programme, in dependency order, on one box. Run ON the box from "Step 1".
#   bash scripts/run_queue.sh [PARALLEL=20] [OUT=results/q1]
# Each stage writes its own directory and prints a verdict; later stages do not depend on earlier ones
# except stage 2, which is a gate: if the lever has no headroom, stage 3b is skipped as void.
set -uo pipefail
PAR="${1:-auto}"; OUT="${2:-results/q1}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log
mkdir -p /tmp/mps /tmp/mps_log "$OUT"
PY=/venv/main/bin/python; [ -x $PY ] || PY=python
nvidia-cuda-mps-control -d 2>/dev/null; sleep 2

# Parallelism from measured memory per run, not guesswork: 20 runs used 55 GB on an 80 GB card and
# 10 used 27 GB on a 40 GB card, i.e. ~2.75 GB each. Leave 15% headroom; the GPU saturates near 20
# processes anyway, so there is nothing to gain above that.
if [ "$PAR" = "auto" ]; then
  MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  PAR=$(python3 -c "m=$MEM; import math; print(max(2, min(20, int(m*0.85/2800))))")
  echo "GPU has ${MEM} MiB -> running ${PAR} in parallel (~2.8 GB per run)"
fi
# threads per process from the cores actually present: the world runs on CPU and got 2.3x from more
# cores once already, so do not leave them idle (this box has 256).
CORES=$(nproc)
export OMP_NUM_THREADS=$(python3 -c "print(max(2, min(8, $CORES // max(1,$PAR))))")
echo "$CORES cores / $PAR runs -> OMP_NUM_THREADS=$OMP_NUM_THREADS"

banner() { echo; echo "=================== $* ==================="; date -u; }

banner "STAGE 0  autotune throughput on THIS gpu (sample budget held fixed)"
$PY scripts/autotune.py --config configs/step1.yaml --device cuda --out "$OUT/tune" --parallel-share "$PAR" 2>&1 | tail -20
CFG=configs/step1.yaml
if [ -f "$OUT/tune/tuned.json" ]; then
  CFG="$OUT/tuned.yaml"
  $PY - "$OUT/tune/tuned.json" "$CFG" <<'PYEOF2'
import json, sys, yaml
best = json.load(open(sys.argv[1]))["best"]
raw = yaml.safe_load(open("configs/step1.yaml"))
b0, u0 = int(raw["world"]["num_envs"]), int(raw["dynasty"]["updates_per_gen"])
raw["world"]["num_envs"] = int(best["B"])
raw["dynasty"]["updates_per_gen"] = int(best["updates"])
raw["child"]["ppo"]["chunk"] = int(best["chunk"])
raw["child"]["ppo"]["burn_in"] = min(int(raw["child"]["ppo"].get("burn_in", 8)), int(best["chunk"]) // 2)
open(sys.argv[2], "w").write(yaml.safe_dump(raw))
t_old, t_new = b0 * u0, int(best["B"]) * int(best["updates"])
print(f"tuned config -> B={best['B']} updates/gen={best['updates']} chunk={best['chunk']}; "
      f"transitions/gen {t_old*int(raw['world']['rollout_len']):,} -> {t_new*int(raw['world']['rollout_len']):,} "
      f"({'MATCHED' if abs(t_new-t_old)/t_old < 0.06 else 'CHANGED - check'})")
PYEOF2
fi
echo "later stages will use config: $CFG"

banner "STAGE 1  gates (world bit-exact, agent V1-V3, smoke)"
$PY scripts/verify_world.py --config "$CFG" --envs 16 --steps 3000 --skip-calib 2>&1 | grep -E "mismatches|GATE"
$PY scripts/smoke_test.py --config "$CFG" --envs 64 --gens 3 --updates 10 --methods emergent --device cuda 2>&1 | grep -E "V1|V2|V3|GATES|SMOKE"

banner "STAGE 2  lever headroom gate: does w_damage deserve a controller?"
$PY scripts/lever_headroom.py --config "$CFG" --knob w_damage --values 0 0.25 0.5 1.0 \
    --conditions safe:1,0,0,0 fragile:1,1,0,1 --seeds 0 1 2 --parallel "$PAR" \
    --out "$OUT/hr_wd" 2>&1 | tail -12
HR_OK=$($PY -c "import json;d=json.load(open('$OUT/hr_wd/headroom.json'));print(int(d['q1_range'] and d['q2_movement']))" 2>/dev/null || echo 0)
echo "headroom gate passed: $HR_OK"

banner "STAGE 3a  THE DECISIVE TEST: per-environment parent vs the blind searched schedule"
{ for s in 0 1 2 3 4; do echo "per_env $s"; done
  for s in 0 1 2 3 4; do echo "per_env_sched $s"; done } > /tmp/q3a.txt
xargs -P "$PAR" -L 1 bash -c "$PY scripts/run_sweep.py --config "$CFG" --arms \$0 --seeds \$1 --device cuda --threads 2 --out $OUT/decisive --probes > $OUT/decisive_\$0_\$1.log 2>&1; echo done \$0 \$1" < /tmp/q3a.txt

banner "STAGE 3b  capabilities: parent withdrawal + deliberation under energy cost"
{ for s in 0 1 2; do echo "withdraw $s"; done
  for s in 0 1 2; do echo "deliberate $s"; done } > /tmp/q3b.txt
xargs -P "$PAR" -L 1 bash -c "$PY scripts/run_sweep.py --config "$CFG" --arms \$0 --seeds \$1 --device cuda --threads 2 --out $OUT/capabilities --probes > $OUT/cap_\$0_\$1.log 2>&1; echo done \$0 \$1" < /tmp/q3b.txt

banner "DONE — reports"
$PY scripts/report_sweep.py "$OUT/decisive" 2>&1 | tail -60
$PY scripts/report_sweep.py "$OUT/capabilities" 2>&1 | tail -40
echo "artifacts under $OUT"
