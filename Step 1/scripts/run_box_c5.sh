#!/usr/bin/env bash
# OBS 5.248 on box C (its minds and models already there from run_box_c.sh), from "Step 1": box C's Meta-World tests
# again with MU_GRASP_SEEN=1 (a grasp may close as high as the thing's top, as seen):
#   (1) the declared ML45 measurement: PJ45S_mpsn (P45_rel_s0-4, L45's models, schemas; results/boxc5/ml45);
#   (2) gate GS: PJR_mpsn (P_s0-9, L_s0-9's models) on the development split, both ways (results/boxc5/dev).
# Each paired later with box C's PJ45S_mp and PJR_mp. Env: MW, JOBS (default 6), WORKERS (default 16), NEED_GB (34),
# NO_WB=1 (no W&B stream).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}; S=results/boxc; C=results/boxc5
mkdir -p $C/dev $C/ml45 $C/logs
J=${JOBS:-6}; W=${WORKERS:-16}; NEED=${NEED_GB:-34}
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
$MW -c "import metaworld, mujoco, torch" >> $C/logs/mw_setup.log 2>&1 || log "Meta-World setup FAILED"
T45=$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML45_V3['test']))")
log "setup done"
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxc5 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxc5 --until $C/done $C/dev $C/ml45 $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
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
JF=$C/jobs.txt; : > $JF
ACT="MU_HONEST=1 MU_STRUCTURE=act MU_MOTOR=learned MU_REPEAT=1 MU_EVAL_BOTH=1 MU_JUMP=1 MU_MOTOR_PARTS=1 MU_GRASP_SEEN=1"
for s in 0 1 2 3 4; do                                                                # ML45 first: the slower tasks
  echo "PJ45S_mpsn_s$s|env $ACT MU_EXPLAIN=both MU_SCHEMA=1 $MW scripts/dev_eval_mw.py --tasks $T45 --goals 10 --workers $W --mind $S/minds/P45_rel_s$s.pkl --models $S/models/L45_s$s --out $C/ml45/PJ45S_mpsn_s$s.txt --out-own $C/ml45/PJ45S_mpsn_own_s$s.txt" >> $JF
done
for s in 0 1 2 3 4 5 6 7 8 9; do
  echo "PJR_mpsn_s$s|env $ACT $MW scripts/dev_eval_mw.py --goals 20 --workers $W --mind $S/minds/P_s$s.pkl --models $S/models/L_s$s --out $C/dev/PJR_mpsn_s$s.txt --out-own $C/dev/PJR_mpsn_own_s$s.txt" >> $JF
done
while IFS='|' read -r name cmd; do
  while [ "$(alive)" -ge "$J" ] || [ "$(mem_free)" -lt "$NEED" ]; do sleep 20; done
  ( log "started $name"; if bash -c "$cmd > $C/logs/$name.log 2>&1"; then log "$name done"; else log "$name FAILED"; fi ) &
  sleep 20
done < $JF
wait
log "all done"; touch $C/done
