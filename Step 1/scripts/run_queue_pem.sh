#!/usr/bin/env bash
# ADR-E46 PARALLEL EMOTION-MEMORY batch (math/14). Run ON the box from "Step 1":  bash scripts/run_queue_pem.sh [PARALLEL=auto|N] [OUT=results/pem]
# 7 arms x 4 seeds, one life each at 256 envs (two waves on a 96 GB card): stable world (P1-P3) and flip world (P1-P4).
# Stage 1 smoke-runs every arm with the probes and aborts on any failure.
set -uo pipefail
PAR="${1:-auto}"; OUT="${2:-results/pem}"
if [ "$PAR" = auto ]; then          # as many 256-env runs as fit (4.3-5 GB peak each; 20 ran fine, 29 ran out), at most 20
  MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
  PAR=$(( ${MEM:-0} / 5000 )); [ "$PAR" -gt 20 ] && PAR=20; [ "$PAR" -lt 1 ] && PAR=1
fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /tmp/mps /tmp/mps_log "$OUT"
PY=/venv/main/bin/python; [ -x $PY ] || PY=python
nvidia-cuda-mps-control -d 2>/dev/null; sleep 2
CORES=$(nproc); export OMP_NUM_THREADS=$(python3 -c "print(max(2, min(8, $CORES // max(1,$PAR))))")
banner() { echo; echo "=================== $* ==================="; date -u; }
nvidia-smi --query-gpu=name,power.limit,memory.total --format=csv,noheader
echo "$CORES cores, $PAR parallel, OMP_NUM_THREADS=$OMP_NUM_THREADS"
CFG="$OUT/pem.yaml"
$PY - "$CFG" <<'PYEOF'
import sys, yaml
raw = yaml.safe_load(open("configs/step1.yaml"))
raw["child"]["ppo"]["chunk"] = 16; raw["child"]["ppo"]["burn_in"] = 8
open(sys.argv[1], "w").write(yaml.safe_dump(raw))
PYEOF
ARMS="pem_plain_stable pem_plaingut_stable pem_parallel_stable pem_serial_stable pem_plain_flip pem_parallel_flip pem_parallel_fixedq_flip"

banner "STAGE 1  gate: every arm at tiny size with the pem probes (aborts on any failure)"
rm -rf /tmp/pem_smoke
printf "%s\n" $ARMS | WANDB_MODE=disabled xargs -P 7 -I ARM bash -c \
  "$PY scripts/run_sweep.py --config $CFG --arms ARM --seeds 99 --envs 16 --gens 1 --updates 12 --trace-rollouts 4 --threads 2 --device cuda --probes --probe-set pem --out /tmp/pem_smoke/runs > /tmp/pem_smoke_ARM.log 2>&1 || { echo SMOKE-FAIL ARM; exit 255; }"
if [ $? -ne 0 ]; then echo "STAGE 1 FAILED — see /tmp/pem_smoke_*.log"; touch "$OUT/ABORTED"; exit 1; fi
n=$(ls /tmp/pem_smoke/runs/*/*_probes.json 2>/dev/null | wc -l); [ "$n" -ge 7 ] || { echo "STAGE 1 FAILED: $n/7 probe files"; touch "$OUT/ABORTED"; exit 1; }
echo "STAGE 1 PASSED"

banner "STAGE 2  28 runs"
Q=/tmp/qpem.txt; : > $Q
for a in $ARMS; do for s in 0 1 2 3; do echo "$a $s" >> $Q; done; done
RUN="$PY scripts/run_sweep.py --config $CFG --arms \$0 --seeds \$1 --device cuda --threads 2 --trace-rollouts 8 --probes --probe-set pem --out $OUT/runs > $OUT/\$0_\$1.log 2>&1 && echo done \$0 \$1 || echo FAIL \$0 \$1"
xargs -P "$PAR" -L 1 bash -c "$RUN" < $Q
: > /tmp/qpem_missing.txt
while read a s; do [ -f "$OUT/runs/$a/vanilla_seed$s.json" ] || echo "$a $s" >> /tmp/qpem_missing.txt; done < $Q
if [ -s /tmp/qpem_missing.txt ]; then banner "re-feeding $(wc -l < /tmp/qpem_missing.txt) missing runs"; xargs -P "$PAR" -L 1 bash -c "$RUN" < /tmp/qpem_missing.txt; fi
banner "COMPLETENESS"
while read a s; do [ -f "$OUT/runs/$a/vanilla_seed$s.json" ] || echo "MISSING run $a $s"; [ -f "$OUT/runs/$a/vanilla_seed${s}_probes.json" ] || echo "MISSING probes $a $s"; done < $Q
banner "DONE — verdicts"
$PY scripts/report_pem.py "$OUT/runs" 2>&1 | tee "$OUT/verdict.txt"
$PY scripts/upload_results.py "$OUT" pem 2>&1 | tail -2
touch $OUT/DONE
echo "pull with: bash scripts/pull_results.sh <ip> <port> pem"
