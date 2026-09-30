#!/usr/bin/env bash
# ADR-E44 FOUNDATION batch (math/12 as amended 2026-09-30, OBS 5.39). Run ON the box from "Step 1":
#   bash scripts/run_queue_core.sh [PARALLEL=auto|N] [OUT=results/core]
# Stage 1 smoke-runs EVERY arm at tiny size and aborts on any failure. Stage 2 runs 60 runs, stable-world F1 arms
# first; a watcher computes F1-stable once those are complete and, if it fails, stops the queue (touch STOP) so
# the box can be released. Crashed runs print FAIL. Missing runs are re-fed once. DONE marks completion.
set -uo pipefail
PAR="${1:-auto}"; OUT="${2:-results/core}"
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
CORES=$(nproc)
export OMP_NUM_THREADS=$(python3 -c "print(max(2, min(8, $CORES // max(1,$PAR))))")
banner() { echo; echo "=================== $* ==================="; date -u; }
nvidia-smi --query-gpu=name,power.limit,memory.total --format=csv,noheader
echo "$CORES cores, $PAR parallel, OMP_NUM_THREADS=$OMP_NUM_THREADS"

# box config: the canonical yaml with the A100/RTX-tuned replay chunk (OBS 5.17); arms carry everything else
CFG="$OUT/core.yaml"
$PY - "$CFG" <<'PYEOF'
import sys, yaml
raw = yaml.safe_load(open("configs/step1.yaml"))
raw["child"]["ppo"]["chunk"] = 16; raw["child"]["ppo"]["burn_in"] = 8
open(sys.argv[1], "w").write(yaml.safe_dump(raw))
PYEOF

banner "STAGE 1  gate: every arm, tiny size, with probes (aborts on any failure)"
ARMS="core_stable plain_stable core_alone_stable core_reset_stable core_flip core_alone_flip plain_flip"
rm -rf /tmp/core_smoke
printf "%s\n" $ARMS | WANDB_MODE=disabled xargs -P 7 -I ARM bash -c \
  "$PY scripts/run_sweep.py --config $CFG --arms ARM --seeds 99 --envs 16 --gens 2 --updates 12 --trace-rollouts 4 --threads 2 --device cuda --probes --out /tmp/core_smoke/runs > /tmp/core_smoke_ARM.log 2>&1 || { echo SMOKE-FAIL ARM; exit 255; }"
if [ $? -ne 0 ]; then echo "STAGE 1 FAILED — see /tmp/core_smoke_*.log. Aborting before any real run."; touch "$OUT/ABORTED"; exit 1; fi
$PY - <<'PYEOF' || { echo "STAGE 1 FAILED: probe keys missing"; touch "$OUT/ABORTED"; exit 1; }
import json, glob, sys
need = {"poison_live", "poison_frozen", "poison_live_zlesion", "sham_live", "sham_frozen", "sham_live_zlesion"}
fs = glob.glob("/tmp/core_smoke/runs/*/*_probes.json")
bad = [f for f in fs if not need <= set(json.load(open(f)).get("ADAPT", {}))]
print(f"smoke probes: {len(fs)} files, {len(bad)} missing sham/poison keys"); sys.exit(1 if bad or len(fs) < 7 else 0)
PYEOF
echo "STAGE 1 PASSED"

banner "STAGE 2  60 runs, stable-world F1 arms first"
Q=/tmp/qcore.txt
{ for s in $(seq 0 9); do echo "core_stable $s"; done
  for s in $(seq 0 13); do echo "plain_stable $s"; done
  for s in 0 1 2 3 4; do echo "core_alone_stable $s"; done
  for s in 0 1 2 3 4; do echo "core_reset_stable $s"; done
  for s in 0 1 2 3 4 5 6; do echo "core_flip $s"; done
  for s in 0 1 2 3 4; do echo "core_alone_flip $s"; done
  for s in $(seq 0 13); do echo "plain_flip $s"; done; } > $Q
RUN="[ -f $OUT/STOP ] && exit 0; $PY scripts/run_sweep.py --config $CFG --arms \$0 --seeds \$1 --device cuda --threads 2 --trace-rollouts 8 --out $OUT/runs --probes > $OUT/\$0_\$1.log 2>&1 && echo done \$0 \$1 || echo FAIL \$0 \$1"

# watcher: F1-stable on the COMPLETE planned n only; on failure stop the rest (running runs finish for diagnosis)
( while true; do
    nc=$(ls $OUT/runs/core_stable/family_seed*.json 2>/dev/null | grep -vc "_criteria\|_probes"); np=$(ls $OUT/runs/plain_stable/vanilla_seed*.json 2>/dev/null | grep -vc "_criteria\|_probes")
    if [ "$nc" -ge 10 ] && [ "$np" -ge 14 ]; then
      $PY - "$OUT/runs" <<'PYEOF'
import sys; sys.path.insert(0, "scripts")
import report_core as rc
from report_e38 import load
A = load(sys.argv[1]); L = {a: rc.level(sys.argv[1], a, A[a])[0] for a in ("core_stable", "plain_stable")}
diff, lb, ok = rc.noninf(L["core_stable"], L["plain_stable"], rc.DELTA["stable"])
print(f"WATCHER F1-stable: diff {diff:+.4f} LB {lb:+.4f} -> {'PASS' if ok else 'FAIL'}"); sys.exit(0 if ok else 3)
PYEOF
      if [ $? -eq 3 ]; then touch $OUT/STOP; echo "F1-stable FAILED: queue stopped; release the box after the running runs finish" > $OUT/ABORTED; fi
      break
    fi
    sleep 60
  done ) > $OUT/watcher.log 2>&1 &

xargs -P "$PAR" -L 1 bash -c "$RUN" < $Q
# re-feed anything missing once (run_sweep skips runs whose result exists)
if [ ! -f $OUT/STOP ]; then
  : > /tmp/qcore_missing.txt
  while read a s; do
    m=$([ "${a#plain}" != "$a" ] && echo vanilla || echo family)
    [ -f "$OUT/runs/$a/${m}_seed$s.json" ] || echo "$a $s" >> /tmp/qcore_missing.txt
  done < $Q
  if [ -s /tmp/qcore_missing.txt ]; then banner "re-feeding $(wc -l < /tmp/qcore_missing.txt) missing runs"; xargs -P "$PAR" -L 1 bash -c "$RUN" < /tmp/qcore_missing.txt; fi
fi
wait

banner "COMPLETENESS"
while read a s; do m=$([ "${a#plain}" != "$a" ] && echo vanilla || echo family)
  [ -f "$OUT/runs/$a/${m}_seed$s.json" ] || echo "MISSING run $a $s"; [ -f "$OUT/runs/$a/${m}_seed${s}_probes.json" ] || echo "MISSING probes $a $s"
done < $Q
cat $OUT/watcher.log 2>/dev/null

banner "DONE — verdicts"
$PY scripts/report_core.py "$OUT/runs" 2>&1 | tee "$OUT/verdict.txt"
$PY scripts/upload_results.py "$OUT" core 2>&1 | tail -2
touch $OUT/DONE
echo "artifacts under $OUT; pull with scripts/pull_results.sh <ip> <port> core"
