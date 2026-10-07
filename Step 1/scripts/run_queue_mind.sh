#!/usr/bin/env bash
# NEXT BOX: THE MIND (OBS 5.61): knowing itself (self-prediction), the parent (honest calls, weaning, internalisation), the body's pain; MU-Bench v2 + the changed world. Run ON the box from "Step 1" (remote_queue.sh does this in tmux):
#   bash scripts/run_queue_mind.sh [PAR_CPU=auto|N] [OUT=results/mind]
# MU-Bench only, CPU only. MU-2 v2.2 (concepts for planning; feeling first judged over the individual look-alike past
# objects, as the expected value of perfect information) against everything, on FRESH seeds 30-39: seeds 0-29 informed
# v1-v2.2, so every agent is re-run here. Also (OBS 5.54): vanilla PPO, TD3 (continuous force) and VariBAD baselines;
# every agent also meets the SAME 3,000-object stream and learns as it goes (AUC, breaks while learning); and 8 long MU-1
# lives (150 rollouts = 4.9 M steps, PPO's full training budget; fresh seeds 8-11; no probes) for the grid AUC figure. One job per (agent, seed) -> mubench/mubench_<agent>_seeds<s>.json. About 20 minutes
# on 200 cores; the RL baselines' training dominates.
set -uo pipefail
PAR_CPU="${1:-auto}"; OUT="${2:-results/mind}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)"
mkdir -p "$OUT"
PY=/venv/main/bin/python; [ -x $PY ] || PY=python
CORES=$(nproc)
# MU-1 jobs use 2 torch threads each, MU-Bench jobs 1: about one job per 2 cores
if [ "$PAR_CPU" = auto ]; then PAR_CPU=$(( CORES / 2 )); [ "$PAR_CPU" -gt 96 ] && PAR_CPU=96; [ "$PAR_CPU" -lt 2 ] && PAR_CPU=2; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
banner() { echo; echo "=================== $* ==================="; date -u; }
echo "$CORES cores, $PAR_CPU jobs at a time"
CFG="$OUT/mind.yaml"
$PY - "$CFG" <<'PYEOF'
import sys, yaml
raw = yaml.safe_load(open("configs/step1.yaml"))
raw["child"]["ppo"]["chunk"] = 16; raw["child"]["ppo"]["burn_in"] = 8      # as the first MU batch (results/und)
open(sys.argv[1], "w").write(yaml.safe_dump(raw))
PYEOF
AGENTS="mu2ep mu2ep_wean mu2eb mu2eb_nopain mu2e rl2 ppo ladder oracle"
MB_SEEDS="80 81 82 83 84 85 86 87 88 89"

banner "STAGE 1  gate (tiny): every agent on MU-Bench"
rm -rf /tmp/mind_smoke; mkdir -p /tmp/mind_smoke
for a in $AGENTS; do
  ( WANDB_MODE=disabled $PY scripts/run_mubench.py --agents $a --seeds 99 --dev 6 --test 3 --bench v2 --change 10 --train 60 --online 60 --tag "$a" \
      --out /tmp/mind_smoke/mubench > "/tmp/mind_smoke_mb_$a.log" 2>&1 || echo "SMOKE-FAIL mubench $a" ) &
done
wait
j=$(ls /tmp/mind_smoke/mubench/*.json 2>/dev/null | wc -l); k=1
o=$(grep -l '"online"' /tmp/mind_smoke/mubench/*.json 2>/dev/null | wc -l)
e=$(grep -l '"eval_curve"' /tmp/mind_smoke/mubench/*.json 2>/dev/null | wc -l)
e=99
if [ "$j" -lt 9 ] || [ "$o" -lt 9 ]; then
  echo "STAGE 1 FAILED: $j/9 MU-Bench agents, $o with an online stream, $e with an evaluation curve"; grep -l Traceback /tmp/mind_smoke_*.log
  touch "$OUT/ABORTED"; exit 1
fi
$PY scripts/report_mubench.py /tmp/mind_smoke/mubench > /tmp/mind_smoke_report.txt 2>&1 || { echo "STAGE 1 FAILED: report_mubench"; touch "$OUT/ABORTED"; exit 1; }
$PY scripts/report_auc.py /tmp/mind_smoke/mubench >> /tmp/mind_smoke_report.txt 2>&1 || { echo "STAGE 1 FAILED: report_auc"; touch "$OUT/ABORTED"; exit 1; }
echo "STAGE 1 PASSED"

banner "STAGE 2  $(( $(echo $AGENTS | wc -w) * 10 )) MU-Bench (agent, seed) jobs"
# job lines: "mubench <agent> - <seed>" (4 fields); the RL agents (longest) first
Q=/tmp/qmind.txt; : > $Q
for a in $AGENTS; do for s in $MB_SEEDS; do echo "mubench $a - $s" >> $Q; done; done
cat > /tmp/qmind_run.sh <<SH
#!/usr/bin/env bash
k=\$1; a=\$2; w=\$3; s=\$4
case \$k in
  mubench) $PY scripts/run_mubench.py --agents \$a --seeds \$s --dev 60 --test 30 --bench v2 --change 40 --train 3000 --online 3000 --tag "\$a" --out $OUT/mubench > "$OUT/mubench_\${a}_\$s.log" 2>&1 ;;
  mulong)  $PY scripts/run_mu.py --config $CFG --world \$w --variant \$a --seeds \$s --life-rollouts 150 --no-probes --out $OUT/mu_long --device cpu --threads 2 > $OUT/mulong_\${w}_\$s.log 2>&1 ;;
esac && echo "done \$k \$a \$w \$s" || echo "FAIL \$k \$a \$w \$s"
SH
chmod +x /tmp/qmind_run.sh
xargs -P "$PAR_CPU" -L 1 /tmp/qmind_run.sh < $Q
missing() { while read k a w s; do
    case $k in
      mubench) [ -f "$OUT/mubench/mubench_${a}_seeds$s.json" ] || echo "$k $a $w $s" ;;
      mulong)  [ -f "$OUT/mu_long/mu_${a}_${w}/mu_seed$s.json" ] || echo "$k $a $w $s" ;;
    esac; done < $Q; }
missing > /tmp/qmind_missing.txt
if [ -s /tmp/qmind_missing.txt ]; then
  banner "re-feeding $(wc -l < /tmp/qmind_missing.txt) missing jobs"
  xargs -P "$PAR_CPU" -L 1 /tmp/qmind_run.sh < /tmp/qmind_missing.txt
fi
banner "COMPLETENESS"
missing | sed 's/^/MISSING /'
banner "DONE — verdicts"
{ $PY scripts/report_mind.py "$OUT"; echo; $PY scripts/report_auc.py "$OUT/mubench"; echo; $PY scripts/report_mubench.py "$OUT/mubench"; } 2>&1 | tee "$OUT/verdict.txt"
$PY scripts/upload_results.py "$OUT" mind 2>&1 | tail -2
touch $OUT/DONE
echo "pull with: bash scripts/watch_and_pull.sh <ip> <port> mind   (it pulls the moment DONE appears)"
