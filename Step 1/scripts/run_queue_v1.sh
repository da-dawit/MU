#!/usr/bin/env bash
# NEXT BOX (v1, OBS 5.50). Run ON the box from "Step 1" (remote_queue.sh does this in tmux):
#   bash scripts/run_queue_v1.sh [PAR_CPU=auto|N] [OUT=results/v1]
# Everything here runs on CPU (MuJoCo; MU-1 is small tensors), so a box with MANY CORES is what matters, not the GPU.
#  - MU-Bench with physics v1 (no contact flicker), FRESH seeds 10-19 (seeds 0-9 informed the v1 diagnosis), 15 agents:
#    MU-2 v1 and its ablations (fear 0.75, no fear, no essence route, no heft), the frozen MU-2 v0, visual analogy,
#    the gentle-then-double ladder, oracle, fixed 10 N, and the trained baselines (PG, RL² on 3,000 objects; RL² on 300
#    and 60, PG on 60: matched experience). One job per (agent, seed) -> mubench/mubench_<agent>_seeds<s>.json.
#  - MU-1 with the exact-variance analogy prior and the regime-split M2 probe: 4 variants x 2 worlds x FRESH seeds 4-7.
# Stage 1 smoke-tests every path; the queue aborts (ABORTED) rather than burning money on a broken path.
set -uo pipefail
PAR_CPU="${1:-auto}"; OUT="${2:-results/v1}"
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
CFG="$OUT/v1.yaml"
$PY - "$CFG" <<'PYEOF'
import sys, yaml
raw = yaml.safe_load(open("configs/step1.yaml"))
raw["child"]["ppo"]["chunk"] = 16; raw["child"]["ppo"]["burn_in"] = 8      # as the first MU batch (results/und)
open(sys.argv[1], "w").write(yaml.safe_dump(raw))
PYEOF
AGENTS="rl2 pg rl2@300 rl2@60 pg@60 mu2 mu2_fear75 mu2_nofear mu2_noessence mu2_noprobe mu2_v0 visual ladder oracle fixed10"
MB_SEEDS="10 11 12 13 14 15 16 17 18 19"
MU_SEEDS="4 5 6 7"

banner "STAGE 1  gate (tiny): every agent on MU-Bench; every MU-1 variant with probes"
rm -rf /tmp/v1_smoke; mkdir -p /tmp/v1_smoke
for a in $AGENTS; do
  ( WANDB_MODE=disabled $PY scripts/run_mubench.py --agents $a --seeds 99 --dev 6 --test 3 --train 20 --tag "$a" \
      --out /tmp/v1_smoke/mubench > "/tmp/v1_smoke_mb_$a.log" 2>&1 || echo "SMOKE-FAIL mubench $a" ) &
done
for w in stable flip; do for v in full nojump noanalogy nolink; do
  ( WANDB_MODE=disabled $PY scripts/run_mu.py --config $CFG --world $w --variant $v --seeds 99 --envs 16 --life-rollouts 2 \
      --out /tmp/v1_smoke/mu --device cpu --threads 1 > /tmp/v1_smoke_mu_${v}_$w.log 2>&1 || echo "SMOKE-FAIL mu $v $w" ) &
done; done; wait
j=$(ls /tmp/v1_smoke/mubench/*.json 2>/dev/null | wc -l); k=$(ls /tmp/v1_smoke/mu/*/mu_seed99.json 2>/dev/null | wc -l)
m2=$(grep -l '"M2"' /tmp/v1_smoke/mu/*/mu_seed99.json 2>/dev/null | wc -l)
if [ "$j" -lt 15 ] || [ "$k" -lt 8 ] || [ "$m2" -lt 8 ]; then
  echo "STAGE 1 FAILED: $j/15 MU-Bench agents, $k/8 MU-1 runs, $m2/8 with the M2 split"; grep -l Traceback /tmp/v1_smoke_*.log
  touch "$OUT/ABORTED"; exit 1
fi
$PY scripts/report_mubench.py /tmp/v1_smoke/mubench > /tmp/v1_smoke_report.txt 2>&1 || { echo "STAGE 1 FAILED: report_mubench"; touch "$OUT/ABORTED"; exit 1; }
echo "STAGE 1 PASSED"

banner "STAGE 2  32 MU-1 lives + $(( $(echo $AGENTS | wc -w) * 10 )) MU-Bench (agent, seed) jobs"
# job lines: "mu <variant> <world> <seed>" | "mubench <agent> - <seed>"   (always 4 fields); longest first
Q=/tmp/qv1.txt; : > $Q
for w in stable flip; do for v in full nojump noanalogy nolink; do for s in $MU_SEEDS; do echo "mu $v $w $s" >> $Q; done; done; done
for a in $AGENTS; do for s in $MB_SEEDS; do echo "mubench $a - $s" >> $Q; done; done
cat > /tmp/qv1_run.sh <<SH
#!/usr/bin/env bash
k=\$1; a=\$2; w=\$3; s=\$4
case \$k in
  mu)      $PY scripts/run_mu.py --config $CFG --world \$w --variant \$a --seeds \$s --out $OUT/mu --device cpu --threads 2 > $OUT/mu_\${a}_\${w}_\$s.log 2>&1 ;;
  mubench) $PY scripts/run_mubench.py --agents \$a --seeds \$s --dev 60 --test 30 --train 3000 --tag "\$a" --out $OUT/mubench > "$OUT/mubench_\${a}_\$s.log" 2>&1 ;;
esac && echo "done \$k \$a \$w \$s" || echo "FAIL \$k \$a \$w \$s"
SH
chmod +x /tmp/qv1_run.sh
xargs -P "$PAR_CPU" -L 1 /tmp/qv1_run.sh < $Q
missing() { while read k a w s; do
    case $k in
      mu)      [ -f "$OUT/mu/mu_${a}_${w}/mu_seed$s.json" ] || echo "$k $a $w $s" ;;
      mubench) [ -f "$OUT/mubench/mubench_${a}_seeds$s.json" ] || echo "$k $a $w $s" ;;
    esac; done < $Q; }
missing > /tmp/qv1_missing.txt
if [ -s /tmp/qv1_missing.txt ]; then
  banner "re-feeding $(wc -l < /tmp/qv1_missing.txt) missing jobs"
  xargs -P "$PAR_CPU" -L 1 /tmp/qv1_run.sh < /tmp/qv1_missing.txt
fi
banner "COMPLETENESS"
missing | sed 's/^/MISSING /'
banner "DONE — verdicts"
{ $PY scripts/report_mu.py "$OUT/mu"; echo; $PY scripts/report_mubench.py "$OUT/mubench"; } 2>&1 | tee "$OUT/verdict.txt"
$PY scripts/upload_results.py "$OUT" v1 2>&1 | tail -2
touch $OUT/DONE
echo "pull with: bash scripts/watch_and_pull.sh <ip> <port> v1   (it pulls the moment DONE appears)"
