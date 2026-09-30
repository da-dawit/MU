#!/usr/bin/env bash
# ADR-E45 DIAGNOSTIC batch (math/13). Run ON the box from "Step 1":  bash scripts/run_queue_diag.sh [PARALLEL=auto|N] [OUT=results/diag]
# 9 arms x 4 seeds, one life each at 256 envs (two waves at 18-20 parallel on a 96 GB card). Stage 1 smoke-runs every arm and aborts on failure.
set -uo pipefail
PAR="${1:-auto}"; OUT="${2:-results/diag}"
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
CFG="$OUT/diag.yaml"
$PY - "$CFG" <<'PYEOF'
import sys, yaml
raw = yaml.safe_load(open("configs/step1.yaml"))
raw["child"]["ppo"]["chunk"] = 16; raw["child"]["ppo"]["burn_in"] = 8
open(sys.argv[1], "w").write(yaml.safe_dump(raw))
PYEOF
ARMS="diag_plain diag_plain_gut diag_ours diag_ours_nocry diag_ours_gut diag_ours_gut_both diag_zroute diag_ground diag_ground_ema"

banner "STAGE 1  gate: every arm at tiny size with the burned-once probe (aborts on any failure)"
rm -rf /tmp/diag_smoke
printf "%s\n" $ARMS | WANDB_MODE=disabled xargs -P 9 -I ARM bash -c \
  "$PY scripts/run_sweep.py --config $CFG --arms ARM --seeds 99 --envs 16 --gens 1 --updates 12 --trace-rollouts 4 --threads 2 --device cuda --probes --probe-set diag --out /tmp/diag_smoke/runs > /tmp/diag_smoke_ARM.log 2>&1 || { echo SMOKE-FAIL ARM; exit 255; }"
if [ $? -ne 0 ]; then echo "STAGE 1 FAILED — see /tmp/diag_smoke_*.log"; touch "$OUT/ABORTED"; exit 1; fi
n=$(ls /tmp/diag_smoke/runs/*/*_probes.json 2>/dev/null | wc -l); [ "$n" -ge 9 ] || { echo "STAGE 1 FAILED: $n/9 probe files"; touch "$OUT/ABORTED"; exit 1; }
echo "STAGE 1 PASSED"

banner "STAGE 2  36 runs"
Q=/tmp/qdiag.txt; : > $Q
for a in $ARMS; do for s in 0 1 2 3; do echo "$a $s" >> $Q; done; done
RUN="$PY scripts/run_sweep.py --config $CFG --arms \$0 --seeds \$1 --device cuda --threads 2 --trace-rollouts 8 --probes --probe-set diag --out $OUT/runs > $OUT/\$0_\$1.log 2>&1 && echo done \$0 \$1 || echo FAIL \$0 \$1"
xargs -P "$PAR" -L 1 bash -c "$RUN" < $Q
: > /tmp/qdiag_missing.txt
while read a s; do [ -f "$OUT/runs/$a/vanilla_seed$s.json" ] || echo "$a $s" >> /tmp/qdiag_missing.txt; done < $Q
if [ -s /tmp/qdiag_missing.txt ]; then banner "re-feeding $(wc -l < /tmp/qdiag_missing.txt) missing runs"; xargs -P "$PAR" -L 1 bash -c "$RUN" < /tmp/qdiag_missing.txt; fi
banner "COMPLETENESS"
while read a s; do [ -f "$OUT/runs/$a/vanilla_seed$s.json" ] || echo "MISSING run $a $s"; [ -f "$OUT/runs/$a/vanilla_seed${s}_probes.json" ] || echo "MISSING probes $a $s"; done < $Q
banner "DONE — verdicts"
$PY scripts/report_diag.py "$OUT/runs" 2>&1 | tee "$OUT/verdict.txt"
$PY scripts/upload_results.py "$OUT" diag 2>&1 | tail -2
touch $OUT/DONE
echo "pull with: bash scripts/pull_results.sh <ip> <port> diag"
