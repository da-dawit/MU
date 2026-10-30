#!/usr/bin/env bash
# OBS 5.251 on box E (launch_box_e.sh stages its minds, models and box C's reference files), from "Step 1": the Sawyer
# looks higher for a hold only once holding low has failed on a thing in the task (MU_GRASP_SEEN=1
# MU_GRASP_SEEN_AFTER=3, with OBS 5.241's configuration):
#   (0) a determinism probe: box C's baseline PJR_mp for life 0 again; if it equals box C's goal by goal, the new arm
#       pairs with box C's PJR_mp and PJ45S_mp; else the baseline arm is run here too (PAIR in the log);
#   (1) the declared ML45 measurement: PJ45S_mpsa (P45_rel_s0-4, L45's models, schemas; results/boxe/ml45);
#   (2) gate GA: PJR_mpsa (P_s0-9, L_s0-9's models) on the development split, both ways (results/boxe/dev).
# Env: PY, MW, JOBS (Meta-World tests at once, default 6), WORKERS (each one's, default 16), NEED_GB (default 34).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}; S=results/boxe; mkdir -p $S/dev $S/ml45 $S/logs
J=${JOBS:-6}; W=${WORKERS:-16}; NEED=${NEED_GB:-34}
log() { echo "$(date -u +%H:%M:%S) $*" >> $S/logs/mw_queue.log; }
if [ ! -x "$MW" ]; then                                                               # Meta-World 3.1.1
  { command -v uv >/dev/null || pip install -q uv
    uv venv -q -p $PY --system-site-packages /tmp/mw312
    uv pip install -q --python $MW metaworld==3.1.1 packaging; } >> $S/logs/mw_setup.log 2>&1
fi
$MW -c "import metaworld, mujoco, torch" >> $S/logs/mw_setup.log 2>&1 || log "Meta-World setup FAILED"
T45=$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML45_V3['test']))")
log "setup done"
mem_free() {   # GB this box may still use: its cgroup's limit less what it uses (the page cache left out), else MemAvailable
  local max="" cur="" ina="" avail c
  if [ -f /sys/fs/cgroup/memory.max ]; then
    max=$(cat /sys/fs/cgroup/memory.max); cur=$(cat /sys/fs/cgroup/memory.current)
    ina=$(awk '/^inactive_file / {print $2}' /sys/fs/cgroup/memory.stat 2>/dev/null)
  elif [ -f /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then
    max=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes); cur=$(cat /sys/fs/cgroup/memory/memory.usage_in_bytes)
    ina=$(awk '/^total_inactive_file / {print $2}' /sys/fs/cgroup/memory/memory.stat 2>/dev/null)
  fi
  avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo 2>/dev/null); [ -z "$avail" ] && avail=100000
  if [ -n "$max" ] && [ "$max" != max ] && [ "$max" -lt 1000000000000000 ]; then
    c=$(( (max - cur + ${ina:-0}) / 1073741824 )); [ $c -lt $avail ] && avail=$c
  fi
  echo $avail
}
alive() { pgrep -f "^$MW scripts/dev_eval_mw.py" | wc -l | tr -d ' '; }
BASE="MU_HONEST=1 MU_STRUCTURE=act MU_MOTOR=learned MU_REPEAT=1 MU_EVAL_BOTH=1 MU_JUMP=1 MU_MOTOR_PARTS=1"
NEW="$BASE MU_GRASP_SEEN=1 MU_GRASP_SEEN_AFTER=3"
M=results/boxc/minds; L=results/boxc/models
dev() { echo "$1_s$2|env $3 $MW scripts/dev_eval_mw.py --goals 20 --workers $W --mind $M/P_s$2.pkl --models $L/L_s$2 --out $S/dev/$1_s$2.txt --out-own $S/dev/$1_own_s$2.txt"; }
ml45() { echo "$1_s$2|env $3 MU_EXPLAIN=both MU_SCHEMA=1 $MW scripts/dev_eval_mw.py --tasks $T45 --goals 10 --workers $W --mind $M/P45_rel_s$2.pkl --models $L/L45_s$2 --out $S/ml45/$1_s$2.txt --out-own $S/ml45/$1_own_s$2.txt"; }
run_jobs() {   # name|command lines on stdin, at most J at once, while memory lasts
  while IFS='|' read -r name cmd; do
    while [ "$(alive)" -ge "$J" ] || [ "$(mem_free)" -lt "$NEED" ]; do sleep 20; done
    ( log "started $name"; if bash -c "$cmd > $S/logs/$name.log 2>&1"; then log "$name done"; else log "$name FAILED"; fi ) &
    sleep 20
  done
}
JF=$S/mw_jobs.txt; : > $JF
dev PJR_mp 0 "$BASE" >> $JF                                                         # (0) the probe, first
for s in 0 1 2 3 4; do ml45 PJ45S_mpsa $s "$NEW" >> $JF; done                       # (1)
for s in 0 1 2 3 4 5 6 7 8 9; do dev PJR_mpsa $s "$NEW" >> $JF; done                 # (2)
run_jobs < $JF
wait
SAME=$($MW - "$S/dev/PJR_mp_s0.txt" results/boxc_ref/dev/PJR_mp_s0.txt <<'PYEOF'
import re, sys
def goals(p):
    d = {}
    for line in open(p):
        m = re.match(r"\s+(\S+)\s+evaluation \d+/\d+; per goal (\d+);", line)
        if m: d[m.group(1)] = m.group(2)
    return d
a, b = goals(sys.argv[1]), goals(sys.argv[2])
print(1 if a and a == b else 0)
PYEOF
)
if [ "$SAME" = 1 ]; then
  log "PAIR boxc: the probe equals box C's PJR_mp life 0 goal by goal; the new arm pairs with box C's results"
else
  log "PAIR here: the probe differs from box C's; the baseline arm runs here too"
  : > $JF
  for s in 0 1 2 3 4; do ml45 PJ45S_mp $s "$BASE" >> $JF; done
  for s in 1 2 3 4 5 6 7 8 9; do dev PJR_mp $s "$BASE" >> $JF; done
  run_jobs < $JF
  wait
fi
log "all done"; touch $S/mw_done
