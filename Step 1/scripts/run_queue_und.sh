#!/usr/bin/env bash
# math/15 UNDERSTANDING batch. Run ON the box from "Step 1":  bash scripts/run_queue_und.sh [PARALLEL=auto|N] [OUT=results/und]
# Needs the pem batch's checkpoints at results/pem_ckpt/runs/<arm>/vanilla_seed<s>.pt — push them from the Mac FIRST with
#   bash "Step 1/scripts/push_ckpts.sh" <ip> <port>
# Trains ONE new arm (pem_parallel_both_stable, 4 seeds, with the battery) and probes the 7 trained pem arms (28
# checkpoints) with the understanding battery, weights frozen. Stage 1 smoke-tests both paths and aborts on failure.
set -uo pipefail
PAR="${1:-auto}"; OUT="${2:-results/und}"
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
CFG="$OUT/und.yaml"
$PY - "$CFG" <<'PYEOF'
import sys, yaml
raw = yaml.safe_load(open("configs/step1.yaml"))
raw["child"]["ppo"]["chunk"] = 16; raw["child"]["ppo"]["burn_in"] = 8
open(sys.argv[1], "w").write(yaml.safe_dump(raw))
PYEOF
CK=results/pem_ckpt/runs
NEW=pem_parallel_both_stable
PROBED="pem_plain_stable pem_plaingut_stable pem_parallel_stable pem_serial_stable pem_plain_flip pem_parallel_flip pem_parallel_fixedq_flip"

banner "STAGE 0  the pushed checkpoints are here"
n=$(ls $CK/*/vanilla_seed?.pt 2>/dev/null | wc -l)
[ "$n" -ge 28 ] || { echo "STAGE 0 FAILED: $n/28 checkpoints in $CK — run push_ckpts.sh from the Mac first"; touch "$OUT/ABORTED"; exit 1; }
echo "STAGE 0 PASSED ($n checkpoints)"

banner "STAGE 1  gate (tiny): the new arm trains with the battery; every probed arm's checkpoint runs the battery"
rm -rf /tmp/und_smoke; mkdir -p /tmp/und_smoke/ck
for a in $PROBED; do mkdir -p /tmp/und_smoke/ck/$a; cp $CK/$a/vanilla_seed0.pt /tmp/und_smoke/ck/$a/; done   # outputs never land beside the real ones
( WANDB_MODE=disabled $PY scripts/run_sweep.py --config $CFG --arms $NEW --seeds 99 --envs 16 --gens 1 --updates 12 --trace-rollouts 4 \
    --threads 2 --device cuda --probes --probe-set und --out /tmp/und_smoke/runs > /tmp/und_smoke_train.log 2>&1 || echo "SMOKE-FAIL train" ) &
printf "%s\n" $PROBED | WANDB_MODE=disabled xargs -P 7 -I ARM bash -c \
  "$PY scripts/run_probes.py --config $CFG --runs /tmp/und_smoke/ck --arms ARM --seeds 0 --envs 16 --device cuda > /tmp/und_smoke_ARM.log 2>&1 || echo SMOKE-FAIL ARM"
wait
n=$(ls /tmp/und_smoke/ck/*/vanilla_seed0_und.json 2>/dev/null | wc -l); m=$(ls /tmp/und_smoke/runs/$NEW/vanilla_seed99_probes.json 2>/dev/null | wc -l)
if [ "$n" -lt 7 ] || [ "$m" -lt 1 ]; then
  echo "STAGE 1 FAILED: $n/7 probe files, $m/1 trained+probed"; grep -l Traceback /tmp/und_smoke_*.log; touch "$OUT/ABORTED"; exit 1
fi
echo "STAGE 1 PASSED"

banner "STAGE 2  train 4 seeds of $NEW + probe 28 checkpoints"
Q=/tmp/qund.txt; : > $Q
for s in 0 1 2 3; do echo "train $NEW $s" >> $Q; done                       # longest jobs first
for a in $PROBED; do for s in 0 1 2 3; do echo "probe $a $s" >> $Q; done; done
RUN="if [ \"\$0\" = train ]; then $PY scripts/run_sweep.py --config $CFG --arms \$1 --seeds \$2 --device cuda --threads 2 --trace-rollouts 8 --probes --probe-set und --out $OUT/runs > $OUT/\$1_\$2.log 2>&1 && echo done \$0 \$1 \$2 || echo FAIL \$0 \$1 \$2; else $PY scripts/run_probes.py --config $CFG --runs $CK --arms \$1 --seeds \$2 --device cuda > $OUT/probe_\$1_\$2.log 2>&1 && echo done \$0 \$1 \$2 || echo FAIL \$0 \$1 \$2; fi"
xargs -P "$PAR" -L 1 bash -c "$RUN" < $Q
missing() { while read k a s; do
    if [ "$k" = train ]; then [ -f "$OUT/runs/$a/vanilla_seed$s.json" ] && [ -f "$OUT/runs/$a/vanilla_seed${s}_probes.json" ] || echo "$k $a $s"
    else [ -f "$CK/$a/vanilla_seed${s}_und.json" ] || echo "$k $a $s"; fi; done < $Q; }
missing > /tmp/qund_missing.txt
if [ -s /tmp/qund_missing.txt ]; then banner "re-feeding $(wc -l < /tmp/qund_missing.txt) missing jobs"; xargs -P "$PAR" -L 1 bash -c "$RUN" < /tmp/qund_missing.txt; fi
banner "COMPLETENESS"
missing | sed 's/^/MISSING /'
for a in $PROBED; do mkdir -p "$OUT/probed/$a"; cp $CK/$a/vanilla_seed?_und.json "$OUT/probed/$a/" 2>/dev/null; done   # small; pulled with the rest
banner "DONE — verdicts"
$PY scripts/report_und.py "$OUT" 2>&1 | tee "$OUT/verdict.txt"
$PY scripts/upload_results.py "$OUT" und 2>&1 | tail -2
touch $OUT/DONE
echo "pull with: bash scripts/pull_results.sh <ip> <port> und   (small files first: see docs/OBS.md 5.43)"
