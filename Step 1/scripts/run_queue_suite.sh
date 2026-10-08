#!/usr/bin/env bash
# NEXT BOX: THE MU-BENCH SUITE (OBS 5.65) — every agent on every task (grasp, push, twist, press, drawer), as TD3/DDPG tested
# every method on many tasks; plus parent and child across generations on every task. Run ON the box from "Step 1":
#   bash scripts/run_queue_suite.sh [PAR_CPU=auto|N] [OUT=results/suite]
# Per task: the online 3,000-object stream (AUC, breaks while learning), frozen evaluation curves, the test streams and the
# changed world; RL baselines train on 3,000 objects. FRESH seeds 110-119 (suite), 120-129 (dynasties).
# Verdicts: report_suite.py (S1-S7), report_gen.py per task (GN1-GN7 with emotion v2). CPU only.
set -uo pipefail
PAR_CPU="${1:-auto}"; OUT="${2:-results/suite}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"
mkdir -p "$OUT"
PY=/venv/main/bin/python; [ -x $PY ] || PY=python
CORES=$(nproc)
if [ "$PAR_CPU" = auto ]; then PAR_CPU=$(( CORES / 2 )); [ "$PAR_CPU" -gt 96 ] && PAR_CPU=96; [ "$PAR_CPU" -lt 2 ] && PAR_CPU=2; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
banner() { echo; echo "=================== $* ==================="; date -u; }
echo "$CORES cores, $PAR_CPU jobs at a time"
TASKS="grasp push twist press drawer"
AGENTS="${AGENTS:-rl2 varibad ppo td3 mu2e2 mu2e mu2e_noemotion mu2e2_visual ladder oracle}"
GEN_ARMS="${GEN_ARMS:-mu2eg2 mu2eg2_alone mu2eg2_oracle mu2eg2_calls}"
SEEDS="${SEEDS:-110 111 112 113 114 115 116 117 118 119}"
GEN_SEEDS="${GEN_SEEDS:-120 121 122 123 124 125 126 127 128 129}"

banner "STAGE 1  gate (tiny): every agent and every dynasty arm on every task"
rm -rf /tmp/suite_smoke; mkdir -p /tmp/suite_smoke
for t in $TASKS; do
  for a in $AGENTS; do
    ( WANDB_MODE=disabled $PY scripts/run_mubench.py --task $t --bench v2 --agents $a --seeds 99 --dev 6 --test 3 --change 6 --train 60 --online 60 --eval-curve --tag "$a" \
        --out /tmp/suite_smoke/$t/mubench > "/tmp/suite_smoke_${t}_$a.log" 2>&1 || echo "SMOKE-FAIL $t $a" ) &
  done
  for a in $GEN_ARMS; do
    ( WANDB_MODE=disabled $PY scripts/run_mubench.py --task $t --bench v2 --agents $a --seeds 99 --dynasty 2 --life 30 --leave 15 --tag "$a" \
        --out /tmp/suite_smoke/gen_$t/mubench > "/tmp/suite_smoke_gen_${t}_$a.log" 2>&1 || echo "SMOKE-FAIL gen $t $a" ) &
  done
  wait
done
j=$(ls /tmp/suite_smoke/*/mubench/*.json 2>/dev/null | wc -l); need=$(( $(echo $TASKS | wc -w) * ( $(echo $AGENTS | wc -w) + $(echo $GEN_ARMS | wc -w) ) ))
if [ "$j" -lt "$need" ]; then
  echo "STAGE 1 FAILED: $j/$need smoke results"; grep -l Traceback /tmp/suite_smoke_*.log
  touch "$OUT/ABORTED"; exit 1
fi
$PY scripts/report_suite.py /tmp/suite_smoke > /tmp/suite_smoke_report.txt 2>&1 || { echo "STAGE 1 FAILED: report_suite"; touch "$OUT/ABORTED"; exit 1; }
for t in $TASKS; do GEN_LEAVE=15 $PY scripts/report_gen.py /tmp/suite_smoke/gen_$t >> /tmp/suite_smoke_report.txt 2>&1 || { echo "STAGE 1 FAILED: report_gen $t"; touch "$OUT/ABORTED"; exit 1; }; done
echo "STAGE 1 PASSED"

banner "STAGE 2  suite + dynasty jobs"
# job lines: "<kind> <task> <agent> <seed>"; the RL agents (longest) first
Q=/tmp/qsuite.txt; : > $Q
for a in $AGENTS; do for t in $TASKS; do for s in $SEEDS; do echo "suite $t $a $s" >> $Q; done; done; done
for a in $GEN_ARMS; do for t in $TASKS; do for s in $GEN_SEEDS; do echo "gen $t $a $s" >> $Q; done; done; done
cat > /tmp/qsuite_run.sh <<RUN
#!/usr/bin/env bash
k=\$1; t=\$2; a=\$3; s=\$4
case \$k in
  suite) $PY scripts/run_mubench.py --task \$t --bench v2 --agents \$a --seeds \$s --dev 60 --test 30 --change 40 --train 3000 --online 3000 --eval-curve --tag "\$a" --out $OUT/\$t/mubench > "$OUT/\${t}_\${a}_\$s.log" 2>&1 ;;
  gen)   $PY scripts/run_mubench.py --task \$t --bench v2 --agents \$a --seeds \$s --dynasty 3 --life 1000 --leave 300 --tag "\$a" --out $OUT/gen_\$t/mubench > "$OUT/gen_\${t}_\${a}_\$s.log" 2>&1 ;;
esac && echo "done \$k \$t \$a \$s" || echo "FAIL \$k \$t \$a \$s"
RUN
chmod +x /tmp/qsuite_run.sh
echo "$(wc -l < $Q) jobs"
xargs -P "$PAR_CPU" -L 1 /tmp/qsuite_run.sh < $Q
missing() { while read k t a s; do
    case $k in
      suite) [ -f "$OUT/$t/mubench/mubench_${a}_seeds$s.json" ] || echo "$k $t $a $s" ;;
      gen)   [ -f "$OUT/gen_$t/mubench/mubench_${a}_seeds$s.json" ] || echo "$k $t $a $s" ;;
    esac; done < $Q; }
missing > /tmp/qsuite_missing.txt
if [ -s /tmp/qsuite_missing.txt ]; then
  banner "re-feeding $(wc -l < /tmp/qsuite_missing.txt) missing jobs"
  xargs -P "$PAR_CPU" -L 1 /tmp/qsuite_run.sh < /tmp/qsuite_missing.txt
fi
banner "COMPLETENESS"
missing | sed 's/^/MISSING /'
banner "DONE — verdicts"
{ $PY scripts/report_suite.py "$OUT"; for t in $TASKS; do echo; echo "######## parent and child across generations: $t"; $PY scripts/report_gen.py "$OUT/gen_$t"; done; } 2>&1 | tee "$OUT/verdict.txt"
$PY scripts/upload_results.py "$OUT" suite 2>&1 | tail -2
touch $OUT/DONE
echo "pull with: bash scripts/watch_and_pull.sh <ip> <port> suite"
