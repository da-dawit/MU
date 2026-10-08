#!/usr/bin/env bash
# NEXT BOX (OBS 5.69): (1) THE CHANGING WORLD — every agent lives a 3,000-object stream that switches every 500 objects
# between the ordinary and the changed world (fresh seeds 170-179; report_nonstat.py N1-N4); (2) STANDARD BASELINES —
# Stable-Baselines3 PPO and TD3 on the ordinary suite, on the final confirmation's seeds 150-159 (paired with OBS 5.68).
#   bash scripts/run_queue_nonstat.sh [PAR_CPU=auto|N] [OUT=results/nonstat]
set -uo pipefail
PAR_CPU="${1:-auto}"; OUT="${2:-results/nonstat}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT"
PY=/venv/main/bin/python; [ -x $PY ] || PY=python
CORES=$(nproc)
if [ "$PAR_CPU" = auto ]; then PAR_CPU=$(( CORES / 3 )); [ "$PAR_CPU" -gt 160 ] && PAR_CPU=160; [ "$PAR_CPU" -lt 2 ] && PAR_CPU=2; fi
banner() { echo; echo "=================== $* ==================="; date -u; }
echo "$CORES cores, $PAR_CPU jobs at a time"
$PY -m pip install -q "stable-baselines3>=2.3" 2>&1 | tail -1
$PY -c "import stable_baselines3; print('sb3', stable_baselines3.__version__)" || { echo "no stable-baselines3"; touch "$OUT/ABORTED"; exit 1; }
TASKS="grasp push twist press drawer"
AGENTS="rl2 varibad ppo td3 sb3ppo sb3td3 mu2e5 mu2e mu2e_noemotion ladder oracle"
SEEDS="170 171 172 173 174 175 176 177 178 179"; STAT_SEEDS="150 151 152 153 154 155 156 157 158 159"

banner "STAGE 0  CausalWorld feasibility (does not block the queue; OBS 5.69)"
bash scripts/check_causalworld.sh > "$OUT/causalworld_check.txt" 2>&1 &
bash scripts/check_metaworld.sh > "$OUT/metaworld_check.txt" 2>&1 &
bash scripts/check_colosseum.sh > "$OUT/colosseum_check.txt" 2>&1 &
banner "STAGE 1  gate (tiny): every agent on every task, in the changing world; SB3 on the ordinary suite"
rm -rf /tmp/ns_smoke; mkdir -p /tmp/ns_smoke
for t in $TASKS; do
  for a in $AGENTS; do
    ( WANDB_MODE=disabled $PY scripts/run_mubench.py --task $t --bench v2 --agents $a --seeds 99 --dev 4 --test 3 --change 4 --train 60 --online 60 --nonstat 20 --tag "$a" \
        --out /tmp/ns_smoke/$t/mubench > "/tmp/ns_smoke_${t}_$a.log" 2>&1 || echo "SMOKE-FAIL $t $a" ) &
  done
  wait
done
j=$(ls /tmp/ns_smoke/*/mubench/*.json 2>/dev/null | wc -l); need=$(( $(echo $TASKS | wc -w) * $(echo $AGENTS | wc -w) ))
if [ "$j" -lt "$need" ]; then echo "STAGE 1 FAILED: $j/$need"; grep -l Traceback /tmp/ns_smoke_*.log; touch "$OUT/ABORTED"; exit 1; fi
NS_PERIOD=20 $PY scripts/report_nonstat.py /tmp/ns_smoke > /tmp/ns_smoke_report.txt 2>&1 || { echo "STAGE 1 FAILED: report_nonstat"; touch "$OUT/ABORTED"; exit 1; }
echo "STAGE 1 PASSED"

banner "STAGE 2  changing-world + SB3-ordinary jobs"
Q=/tmp/qns.txt; : > $Q
for a in $AGENTS; do for t in $TASKS; do for s in $SEEDS; do echo "ns $t $a $s" >> $Q; done; done; done
for a in sb3ppo sb3td3; do for t in $TASKS; do for s in $STAT_SEEDS; do echo "stat $t $a $s" >> $Q; done; done; done
cat > /tmp/qns_run.sh <<RUN
#!/usr/bin/env bash
k=\$1; t=\$2; a=\$3; s=\$4
case \$k in
  ns)   $PY scripts/run_mubench.py --task \$t --bench v2 --agents \$a --seeds \$s --dev 60 --test 30 --change 40 --train 3000 --online 3000 --nonstat 500 --tag "\$a" --out $OUT/\$t/mubench > "$OUT/\${t}_\${a}_\$s.log" 2>&1 ;;
  stat) $PY scripts/run_mubench.py --task \$t --bench v2 --agents \$a --seeds \$s --dev 60 --test 30 --change 40 --train 3000 --online 3000 --eval-curve --tag "\$a" --out $OUT/sb3_ordinary/\$t/mubench > "$OUT/sb3ord_\${t}_\${a}_\$s.log" 2>&1 ;;
esac && echo "done \$k \$t \$a \$s" || echo "FAIL \$k \$t \$a \$s"
RUN
chmod +x /tmp/qns_run.sh
echo "$(wc -l < $Q) jobs"
xargs -P "$PAR_CPU" -L 1 /tmp/qns_run.sh < $Q
missing() { while read k t a s; do
    case $k in
      ns)   [ -f "$OUT/$t/mubench/mubench_${a}_seeds$s.json" ] || echo "$k $t $a $s" ;;
      stat) [ -f "$OUT/sb3_ordinary/$t/mubench/mubench_${a}_seeds$s.json" ] || echo "$k $t $a $s" ;;
    esac; done < $Q; }
missing > /tmp/qns_missing.txt
if [ -s /tmp/qns_missing.txt ]; then banner "re-feeding $(wc -l < /tmp/qns_missing.txt) missing jobs"; xargs -P 40 -L 1 /tmp/qns_run.sh < /tmp/qns_missing.txt; fi
banner "COMPLETENESS"
missing | sed 's/^/MISSING /'
wait                                                    # the external-benchmark checks (time-boxed) finish their logs
banner "DONE — verdicts"
$PY scripts/report_nonstat.py "$OUT" 2>&1 | tee "$OUT/verdict.txt"
$PY scripts/upload_results.py "$OUT" nonstat 2>&1 | tail -2
touch $OUT/DONE
echo "pull with: bash scripts/watch_and_pull.sh <ip> <port> nonstat"
