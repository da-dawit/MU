#!/usr/bin/env bash
# THE BEST MIND, VALIDATED (OBS 5.82): mu2e15 (touch + feel + law + no futile attempts + anxiety) on FRESH seeds 210-219, on
# every task: (1) the stable suite (S1-S7) against PPO, TD3, RL², VariBAD, SB3 PPO and MFEC, with the CLEAN emotion lesion
# of the same mind (mu2e15_noemo: no E1-E4, no anxiety, no vigilance; touch, feel and law kept) as "no emotion" and a
# looks-only variant (S7); (2) the changing world (N1-N4) against the same agents.
#   bash scripts/run_queue_mind4.sh [PAR_CPU=auto|N] [OUT=results/mind4]
set -uo pipefail
PAR_CPU="${1:-auto}"; OUT="${2:-results/mind4}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT"
PY=/venv/main/bin/python; [ -x $PY ] || PY=python
CORES=$(env -u OMP_NUM_THREADS nproc)
if [ "$PAR_CPU" = auto ]; then PAR_CPU=$(( CORES * 3 / 4 )); [ "$PAR_CPU" -gt 160 ] && PAR_CPU=160; [ "$PAR_CPU" -lt 2 ] && PAR_CPU=2; fi
banner() { echo; echo "=================== $* ==================="; date -u; }
echo "$CORES cores, $PAR_CPU jobs at a time"
$PY -m pip install -q "stable-baselines3>=2.3" 2>&1 | tail -1
TASKS="grasp push twist press drawer"
AGENTS="mu2e15 mu2e15_noemo ppo td3 rl2 varibad sb3ppo mfec oracle"
SEEDS="$(seq -s ' ' 210 219)"

banner "STAGE 1  gate (tiny)"
rm -rf /tmp/m4_smoke; mkdir -p /tmp/m4_smoke
for t in $TASKS; do
  for a in $AGENTS mu2e15_visual; do
    ( WANDB_MODE=disabled $PY scripts/run_mubench.py --task $t --bench v2 --agents $a --seeds 99 --dev 4 --test 3 --change 4 --train 60 --online 60 --nonstat 20 --eval-curve --tag "$a" \
        --out /tmp/m4_smoke/$t/mubench > "/tmp/m4_smoke_${t}_$a.log" 2>&1 || echo "SMOKE-FAIL $t $a" ) &
  done
  wait
done
j=$(ls /tmp/m4_smoke/*/mubench/*.json 2>/dev/null | wc -l); need=$(( 5 * ($(echo $AGENTS | wc -w) + 1) ))
if [ "$j" -lt "$need" ]; then echo "STAGE 1 FAILED: $j/$need"; grep -l Traceback /tmp/m4_smoke_*.log; touch "$OUT/ABORTED"; exit 1; fi
echo "STAGE 1 PASSED"

banner "STAGE 2  the stable suite + the changing world"
Q=/tmp/qm4.txt; : > $Q
for a in $AGENTS mu2e15_visual; do for t in $TASKS; do for s in $SEEDS; do echo "stable $t $a $s" >> $Q; done; done; done
for a in $AGENTS; do for t in $TASKS; do for s in $SEEDS; do echo "ns $t $a $s" >> $Q; done; done; done
cat > /tmp/qm4_run.sh <<RUN
#!/usr/bin/env bash
k=\$1; t=\$2; a=\$3; s=\$4
case \$k in
  stable) $PY scripts/run_mubench.py --task \$t --bench v2 --agents \$a --seeds \$s --dev 60 --test 30 --change 40 --train 3000 --online 3000 --eval-curve --tag "\$a" --out $OUT/stable/\$t/mubench > "$OUT/st_\${t}_\${a}_\$s.log" 2>&1 ;;
  ns)     $PY scripts/run_mubench.py --task \$t --bench v2 --agents \$a --seeds \$s --dev 60 --test 30 --change 40 --train 3000 --online 3000 --nonstat 500 --tag "\$a" --out $OUT/nonstat/\$t/mubench > "$OUT/ns_\${t}_\${a}_\$s.log" 2>&1 ;;
esac && echo "done \$k \$t \$a \$s" || echo "FAIL \$k \$t \$a \$s"
RUN
chmod +x /tmp/qm4_run.sh
echo "$(wc -l < $Q) jobs"
xargs -P "$PAR_CPU" -L 1 /tmp/qm4_run.sh < $Q
missing() { while read k t a s; do
    case $k in
      stable) [ -f "$OUT/stable/$t/mubench/mubench_${a}_seeds$s.json" ] || echo "$k $t $a $s" ;;
      ns)     [ -f "$OUT/nonstat/$t/mubench/mubench_${a}_seeds$s.json" ] || echo "$k $t $a $s" ;;
    esac; done < $Q; }
missing > /tmp/qm4_missing.txt
if [ -s /tmp/qm4_missing.txt ]; then banner "re-feeding $(wc -l < /tmp/qm4_missing.txt) missing jobs"; xargs -P 40 -L 1 /tmp/qm4_run.sh < /tmp/qm4_missing.txt; fi
banner "COMPLETENESS"
missing | sed 's/^/MISSING /'
banner "DONE — verdicts"
{ SUITE_MU=mu2e15 SUITE_NOEMO=mu2e15_noemo SUITE_VIS=mu2e15_visual SUITE_RL="ppo td3 rl2 varibad sb3ppo mfec" $PY scripts/report_suite.py "$OUT/stable"; echo
  NS_MU=mu2e15 NS_NOEMO=mu2e15_noemo NS_RL="ppo td3 rl2 varibad sb3ppo mfec" $PY scripts/report_nonstat.py "$OUT/nonstat"; } 2>&1 | tee "$OUT/verdict.txt"
$PY scripts/upload_results.py "$OUT" mind4 2>&1 | tail -2
touch $OUT/DONE
echo "pull with: bash scripts/watch_and_pull.sh <ip> <port> mind4"
