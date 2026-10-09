#!/usr/bin/env bash
# NEXT BOX (OBS 5.80): ANXIETY ON A POLISHED TABLE. push's stable runs end with a polished-table stream (every puck slides
# further; pushed as usual it falls off the edge; a gentle test push feels it): seeds 150-179 for the calm and the anxious
# mind (mu2e13, mu2e15), the final mind and its clean lesion (mu2e5, mu2e5_noemo) and the deep-RL baselines (PPO, TD3, RL²,
# VariBAD, SB3 PPO, MFEC); and the cost check on every other task (mu2e13 vs mu2e15, seeds 150-159). report_anxiety.py A1-A4.
#   bash scripts/run_queue_mind3.sh [PAR_CPU=auto|N] [OUT=results/mind3]
set -uo pipefail
PAR_CPU="${1:-auto}"; OUT="${2:-results/mind3}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT"
PY=/venv/main/bin/python; [ -x $PY ] || PY=python
CORES=$(env -u OMP_NUM_THREADS nproc)
if [ "$PAR_CPU" = auto ]; then PAR_CPU=$(( CORES * 3 / 4 )); [ "$PAR_CPU" -gt 160 ] && PAR_CPU=160; [ "$PAR_CPU" -lt 2 ] && PAR_CPU=2; fi
banner() { echo; echo "=================== $* ==================="; date -u; }
echo "$CORES cores, $PAR_CPU jobs at a time"
$PY -m pip install -q "stable-baselines3>=2.3" 2>&1 | tail -1
PUSH_AGENTS="mu2e13 mu2e15 mu2e5 mu2e5_noemo ppo td3 rl2 varibad sb3ppo mfec"
OTHER_TASKS="grasp twist press drawer"

banner "STAGE 1  gate (tiny)"
rm -rf /tmp/m3_smoke; mkdir -p /tmp/m3_smoke
for a in $PUSH_AGENTS; do
  ( WANDB_MODE=disabled $PY scripts/run_mubench.py --task push --bench v2 --agents $a --seeds 99 --dev 4 --test 3 --change 6 --train 60 --online 60 --eval-curve --tag "$a" \
      --out /tmp/m3_smoke/push/mubench > "/tmp/m3_smoke_push_$a.log" 2>&1 || echo "SMOKE-FAIL push $a" ) &
done
for t in $OTHER_TASKS; do for a in mu2e13 mu2e15; do
  ( WANDB_MODE=disabled $PY scripts/run_mubench.py --task $t --bench v2 --agents $a --seeds 99 --dev 4 --test 3 --change 6 --train 60 --online 60 --tag "$a" \
      --out /tmp/m3_smoke/$t/mubench > "/tmp/m3_smoke_${t}_$a.log" 2>&1 || echo "SMOKE-FAIL $t $a" ) &
done; done
wait
j=$(ls /tmp/m3_smoke/*/mubench/*.json 2>/dev/null | wc -l); need=$(( $(echo $PUSH_AGENTS | wc -w) + 2 * $(echo $OTHER_TASKS | wc -w) ))
if [ "$j" -lt "$need" ]; then echo "STAGE 1 FAILED: $j/$need"; grep -l Traceback /tmp/m3_smoke_*.log; touch "$OUT/ABORTED"; exit 1; fi
$PY - <<'PYEOF' || { echo "STAGE 1 FAILED: no polished stream"; touch "$OUT/ABORTED"; exit 1; }
import json, glob
x = json.load(open(glob.glob("/tmp/m3_smoke/push/mubench/mubench_mu2e15_seeds99.json")[0]))["mu2e15"][0]
assert any(r["family"].endswith("_polished") for r in x["changed_all_rows"]), "no polished pucks"
print("polished stream present:", len(x["changed_all_rows"]), "objects")
PYEOF
echo "STAGE 1 PASSED"

banner "STAGE 2  the polished table + the cost check"
Q=/tmp/qm3.txt; : > $Q
for a in $PUSH_AGENTS; do for s in $(seq 150 179); do echo "stable push $a $s" >> $Q; done; done
for t in $OTHER_TASKS; do for a in mu2e13 mu2e15; do for s in $(seq 150 159); do echo "stable $t $a $s" >> $Q; done; done; done
cat > /tmp/qm3_run.sh <<RUN
#!/usr/bin/env bash
k=\$1; t=\$2; a=\$3; s=\$4
$PY scripts/run_mubench.py --task \$t --bench v2 --agents \$a --seeds \$s --dev 60 --test 30 --change 40 --train 3000 --online 3000 --eval-curve --tag "\$a" --out $OUT/stable/\$t/mubench > "$OUT/st_\${t}_\${a}_\$s.log" 2>&1 \
  && echo "done \$k \$t \$a \$s" || echo "FAIL \$k \$t \$a \$s"
RUN
chmod +x /tmp/qm3_run.sh
echo "$(wc -l < $Q) jobs"
xargs -P "$PAR_CPU" -L 1 /tmp/qm3_run.sh < $Q
missing() { while read k t a s; do [ -f "$OUT/stable/$t/mubench/mubench_${a}_seeds$s.json" ] || echo "$k $t $a $s"; done < $Q; }
missing > /tmp/qm3_missing.txt
if [ -s /tmp/qm3_missing.txt ]; then banner "re-feeding $(wc -l < /tmp/qm3_missing.txt) missing jobs"; xargs -P 40 -L 1 /tmp/qm3_run.sh < /tmp/qm3_missing.txt; fi
banner "COMPLETENESS"
missing | sed 's/^/MISSING /'
banner "DONE — verdicts"
$PY scripts/report_anxiety.py "$OUT/stable" 2>&1 | tee "$OUT/verdict.txt"
$PY scripts/upload_results.py "$OUT" mind3 2>&1 | tail -2
touch $OUT/DONE
echo "pull with: bash scripts/watch_and_pull.sh <ip> <port> mind3"
