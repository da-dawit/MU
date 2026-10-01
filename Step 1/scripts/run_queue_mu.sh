#!/usr/bin/env bash
# NEXT BOX: math/15 understanding battery + MU-1 (math/16). Run ON the box from "Step 1":  bash scripts/run_queue_mu.sh [PARALLEL=auto|N] [OUT=results/und]
# Needs the pem batch's checkpoints at results/pem_ckpt/runs/<arm>/vanilla_seed<s>.pt — push them from the Mac FIRST with
#   bash "Step 1/scripts/push_ckpts.sh" <ip> <port>
# Trains ONE new arm (pem_parallel_both_stable, 4 seeds, with the battery) and probes the 7 trained pem arms (28
# checkpoints) with the understanding battery, weights frozen; and runs MU-1 (no training: it lives, then is probed) in
# 4 variants x 2 worlds x 4 seeds, on CPU so it never competes with the GPU jobs. Stage 1 smoke-tests all paths.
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
( $PY scripts/run_mubench.py --agents mu2 visual pg rl2 oracle --seeds 99 --dev 6 --test 3 --train 20 --out /tmp/und_smoke/mubench > /tmp/und_smoke_mubench.log 2>&1 || echo "SMOKE-FAIL mubench" ) &
for w in stable flip; do for v in full nojump noanalogy nolink; do
  $PY scripts/run_mu.py --config $CFG --world $w --variant $v --seeds 99 --envs 16 --life-rollouts 2 --out /tmp/und_smoke/mu \
    --device cpu --threads 2 > /tmp/und_smoke_mu_${v}_$w.log 2>&1 || echo "SMOKE-FAIL mu $v $w" &
done; done; wait
n=$(ls /tmp/und_smoke/ck/*/vanilla_seed0_und.json 2>/dev/null | wc -l); m=$(ls /tmp/und_smoke/runs/$NEW/vanilla_seed99_probes.json 2>/dev/null | wc -l)
k=$(ls /tmp/und_smoke/mu/*/mu_seed99.json 2>/dev/null | wc -l); j=$(ls /tmp/und_smoke/mubench/*.json 2>/dev/null | wc -l)
if [ "$n" -lt 7 ] || [ "$m" -lt 1 ] || [ "$k" -lt 8 ] || [ "$j" -lt 1 ]; then
  echo "STAGE 1 FAILED: $n/7 probe files, $m/1 trained+probed, $k/8 MU runs, $j/1 MU-Bench"; grep -l Traceback /tmp/und_smoke_*.log; touch "$OUT/ABORTED"; exit 1
fi
echo "STAGE 1 PASSED"

banner "STAGE 2  train 4 seeds of $NEW + probe 28 checkpoints + 32 MU-1 lives + 10 MU-Bench seeds"
# job lines: "train <arm> - <seed>" | "probe <arm> - <seed>" | "mu <variant> <world> <seed>"  (always 4 fields)
Q=/tmp/qmu.txt; : > $Q
for s in 0 1 2 3; do echo "train $NEW - $s" >> $Q; done                     # longest jobs first
for w in stable flip; do for v in full nojump noanalogy nolink; do for s in 0 1 2 3; do echo "mu $v $w $s" >> $Q; done; done; done
for a in $PROBED; do for s in 0 1 2 3; do echo "probe $a - $s" >> $Q; done; done
for s in 0 1 2 3 4 5 6 7 8 9; do echo "mubench - - $s" >> $Q; done             # MU-Bench (MuJoCo, CPU): 10 seeds
cat > /tmp/qmu_run.sh <<SH
#!/usr/bin/env bash
k=\$1; a=\$2; w=\$3; s=\$4
case \$k in
  train) $PY scripts/run_sweep.py --config $CFG --arms \$a --seeds \$s --device cuda --threads 2 --trace-rollouts 8 --probes --probe-set und --out $OUT/runs > $OUT/\${a}_\$s.log 2>&1 ;;
  probe) $PY scripts/run_probes.py --config $CFG --runs $CK --arms \$a --seeds \$s --device cuda > $OUT/probe_\${a}_\$s.log 2>&1 ;;
  mu)    $PY scripts/run_mu.py --config $CFG --world \$w --variant \$a --seeds \$s --out $OUT/mu --device cpu --threads 4 > $OUT/mu_\${a}_\${w}_\$s.log 2>&1 ;;
  mubench) $PY scripts/run_mubench.py --agents mu2 mu2_noprobe visual pg rl2 oracle fixed10 --seeds \$s --dev 60 --test 30 --train 3000 --out $OUT/mubench > $OUT/mubench_\$s.log 2>&1 ;;
esac && echo "done \$k \$a \$w \$s" || echo "FAIL \$k \$a \$w \$s"
SH
chmod +x /tmp/qmu_run.sh
# two pools: GPU jobs (training, checkpoint probes) limited by GPU memory; CPU jobs (MU-1, MU-Bench) by CPU cores
PAR_CPU=$(( CORES / 4 )); [ "$PAR_CPU" -gt 40 ] && PAR_CPU=40; [ "$PAR_CPU" -lt 2 ] && PAR_CPU=2
echo "pools: $PAR GPU jobs, $PAR_CPU CPU jobs at a time"
grep -E "^(train|probe) " $Q > /tmp/qmu_gpu.txt; grep -E "^(mu|mubench) " $Q > /tmp/qmu_cpu.txt
xargs -P "$PAR" -L 1 /tmp/qmu_run.sh < /tmp/qmu_gpu.txt &
xargs -P "$PAR_CPU" -L 1 /tmp/qmu_run.sh < /tmp/qmu_cpu.txt &
wait
missing() { while read k a w s; do
    case $k in
      train) [ -f "$OUT/runs/$a/vanilla_seed$s.json" ] && [ -f "$OUT/runs/$a/vanilla_seed${s}_probes.json" ] || echo "$k $a $w $s" ;;
      probe) [ -f "$CK/$a/vanilla_seed${s}_und.json" ] || echo "$k $a $w $s" ;;
      mu)    [ -f "$OUT/mu/mu_${a}_${w}/mu_seed$s.json" ] || echo "$k $a $w $s" ;;
      mubench) [ -f "$OUT/mubench/mubench_seeds$s.json" ] || echo "$k $a $w $s" ;;
    esac; done < $Q; }
missing > /tmp/qmu_missing.txt
if [ -s /tmp/qmu_missing.txt ]; then
  banner "re-feeding $(wc -l < /tmp/qmu_missing.txt) missing jobs"
  grep -E "^(train|probe) " /tmp/qmu_missing.txt | xargs -P "$PAR" -L 1 /tmp/qmu_run.sh &
  grep -E "^(mu|mubench) " /tmp/qmu_missing.txt | xargs -P "$PAR_CPU" -L 1 /tmp/qmu_run.sh &
  wait
fi
banner "COMPLETENESS"
missing | sed 's/^/MISSING /'
for a in $PROBED; do mkdir -p "$OUT/probed/$a"; cp $CK/$a/vanilla_seed?_und.json "$OUT/probed/$a/" 2>/dev/null; done   # small; pulled with the rest
banner "DONE — verdicts"
{ $PY scripts/report_und.py "$OUT"; echo; $PY scripts/report_mu.py "$OUT/mu" "$CK"; echo; $PY scripts/report_mubench.py "$OUT/mubench"; } 2>&1 | tee "$OUT/verdict.txt"
$PY scripts/upload_results.py "$OUT" und 2>&1 | tail -2
touch $OUT/DONE
echo "pull with: bash scripts/pull_results.sh <ip> <port> und   (small files first: --exclude *.npz, OBS 5.43)"
