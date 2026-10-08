#!/usr/bin/env bash
# Add-on to the confirmation run (OBS 5.67): MU-2 with the FEEL LAW per past case (`mu2e3`) on the same fresh seeds
# 130-139, every task — paired with suite2's baselines.   bash scripts/run_queue_suite3.sh [PAR_CPU] [OUT=results/suite3]
set -uo pipefail
PAR_CPU="${1:-auto}"; OUT="${2:-results/suite3}"; AGENTS="${AGENTS:-mu2e3}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT"
PY=/venv/main/bin/python; [ -x $PY ] || PY=python
[ "$PAR_CPU" = auto ] && PAR_CPU=100
TASKS="grasp push twist press drawer"; SEEDS="130 131 132 133 134 135 136 137 138 139"
for t in $TASKS; do WANDB_MODE=disabled $PY scripts/run_mubench.py --task $t --bench v2 --agents $AGENTS --seeds 99 --dev 6 --test 3 --change 6 --online 40 --eval-curve --out /tmp/s3smoke/$t > /tmp/s3smoke_$t.log 2>&1 || { echo "SMOKE-FAIL $t"; touch "$OUT/ABORTED"; exit 1; }; done
echo "STAGE 1 PASSED"
Q=/tmp/qs3.txt; : > $Q
for a in $AGENTS; do for t in $TASKS; do for s in $SEEDS; do echo "$t $s $a" >> $Q; done; done; done
cat > /tmp/qs3_run.sh <<RUN
#!/usr/bin/env bash
$PY scripts/run_mubench.py --task \$1 --bench v2 --agents \$3 --seeds \$2 --dev 60 --test 30 --change 40 --online 3000 --eval-curve --tag \$3 --out $OUT/\$1/mubench > "$OUT/\${1}_\${3}_\$2.log" 2>&1 && echo "done \$1 \$2 \$3" || echo "FAIL \$1 \$2 \$3"
RUN
chmod +x /tmp/qs3_run.sh
xargs -P "$PAR_CPU" -L 1 /tmp/qs3_run.sh < $Q
echo "COMPLETE: $(ls $OUT/*/mubench/*.json 2>/dev/null | wc -l) / $(wc -l < $Q)"
touch $OUT/DONE
