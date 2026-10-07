#!/usr/bin/env bash
# NEXT BOX: PARENT AND CHILD ACROSS GENERATIONS (IDEA.md pillar 1; OBS 5.63) on MU-Bench v2. Run ON the box from "Step 1":
#   bash scripts/run_queue_gen.sh [PAR_CPU=auto|N] [OUT=results/gen]
# Five arms (report_gen.py): raised by the last generation's grown MU who answers calls and watches (mu2eg), the same
# without the warning's word (mu2eg_nowords), calls only (mu2eg_calls), an oracle parent (mu2eg_oracle), alone
# (mu2eg_alone). 3 generations x 1,000 objects, childhood 300; FRESH seeds 90-109. About 15 minutes on 112 threads.
set -uo pipefail
PAR_CPU="${1:-auto}"; OUT="${2:-results/gen}"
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
CFG="$OUT/gen.yaml"
$PY - "$CFG" <<'PYEOF'
import sys, yaml
raw = yaml.safe_load(open("configs/step1.yaml"))
raw["child"]["ppo"]["chunk"] = 16; raw["child"]["ppo"]["burn_in"] = 8      # as the first MU batch (results/und)
open(sys.argv[1], "w").write(yaml.safe_dump(raw))
PYEOF
AGENTS="mu2eg mu2eg_nowords mu2eg_calls mu2eg_oracle mu2eg_alone"
MB_SEEDS="$(seq -s " " 90 109)"

banner "STAGE 1  gate (tiny): every agent on MU-Bench"
rm -rf /tmp/gen_smoke; mkdir -p /tmp/gen_smoke
for a in $AGENTS; do
  ( WANDB_MODE=disabled $PY scripts/run_mubench.py --agents $a --seeds 99 --bench v2 --dynasty 3 --life 30 --leave 15 --tag "$a" \
      --out /tmp/gen_smoke/mubench > "/tmp/gen_smoke_mb_$a.log" 2>&1 || echo "SMOKE-FAIL dynasty $a" ) &
done
wait
j=$(grep -l '"dynasty"' /tmp/gen_smoke/mubench/*.json 2>/dev/null | wc -l)
if [ "$j" -lt 5 ]; then
  echo "STAGE 1 FAILED: $j/5 dynasty arms"; grep -l Traceback /tmp/gen_smoke_*.log
  touch "$OUT/ABORTED"; exit 1
fi
GEN_LEAVE=15 $PY scripts/report_gen.py /tmp/gen_smoke > /tmp/gen_smoke_report.txt 2>&1 || { echo "STAGE 1 FAILED: report_gen"; touch "$OUT/ABORTED"; exit 1; }
echo "STAGE 1 PASSED"

banner "STAGE 2  $(( $(echo $AGENTS | wc -w) * 20 )) dynasty (arm, seed) jobs"
# job lines: "mubench <arm> - <seed>" (4 fields)
Q=/tmp/qgen.txt; : > $Q
for a in $AGENTS; do for s in $MB_SEEDS; do echo "mubench $a - $s" >> $Q; done; done
cat > /tmp/qgen_run.sh <<SH
#!/usr/bin/env bash
k=\$1; a=\$2; w=\$3; s=\$4
case \$k in
  mubench) $PY scripts/run_mubench.py --agents \$a --seeds \$s --bench v2 --dynasty 3 --life 1000 --leave 300 --tag "\$a" --out $OUT/mubench > "$OUT/mubench_\${a}_\$s.log" 2>&1 ;;
  mulong)  $PY scripts/run_mu.py --config $CFG --world \$w --variant \$a --seeds \$s --life-rollouts 150 --no-probes --out $OUT/mu_long --device cpu --threads 2 > $OUT/mulong_\${w}_\$s.log 2>&1 ;;
esac && echo "done \$k \$a \$w \$s" || echo "FAIL \$k \$a \$w \$s"
SH
chmod +x /tmp/qgen_run.sh
xargs -P "$PAR_CPU" -L 1 /tmp/qgen_run.sh < $Q
missing() { while read k a w s; do
    case $k in
      mubench) [ -f "$OUT/mubench/mubench_${a}_seeds$s.json" ] || echo "$k $a $w $s" ;;
      mulong)  [ -f "$OUT/mu_long/mu_${a}_${w}/mu_seed$s.json" ] || echo "$k $a $w $s" ;;
    esac; done < $Q; }
missing > /tmp/qgen_missing.txt
if [ -s /tmp/qgen_missing.txt ]; then
  banner "re-feeding $(wc -l < /tmp/qgen_missing.txt) missing jobs"
  xargs -P "$PAR_CPU" -L 1 /tmp/qgen_run.sh < /tmp/qgen_missing.txt
fi
banner "COMPLETENESS"
missing | sed 's/^/MISSING /'
banner "DONE — verdicts"
$PY scripts/report_gen.py "$OUT" 2>&1 | tee "$OUT/verdict.txt"
$PY scripts/upload_results.py "$OUT" gen 2>&1 | tail -2
touch $OUT/DONE
echo "pull with: bash scripts/watch_and_pull.sh <ip> <port> gen   (it pulls the moment DONE appears)"
