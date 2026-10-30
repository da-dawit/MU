#!/usr/bin/env bash
# OBS 5.241 and 5.242 on one box, from "Step 1" (launch_box_c.sh stages and starts it):
#   (1) gate MP: box5's PJR (P_s0-9, L_s0-9's models) on the development split with MU_MOTOR_PARTS=1, both ways
#       (results/boxc/dev/PJR_mp_s<life>.txt), paired later with PJR's own tests;
#   (2) the declared ML45 measurement: PJ45S (P45_rel_s0-4, L45's models, schemas) with MU_MOTOR_PARTS=1
#       (results/boxc/ml45/PJ45S_mp_s<life>.txt);
#   (3) CausalWorld's declared pushing headline: P (results/cw5_gut/lives/P_s*) on the lockbox's worlds 100-149, with the
#       growing push (MU_PLACE=1 MU_NUDGE=0.25: results/cw5_lock_nudge, tag PNL) and without (results/cw5_lock_p, tag
#       PL0), pushing and picking, 50 worlds a protocol;
#   (4) a diagnosis: P_s0 and P_s1 on picking's development worlds, every step logged (CW_STEP_LOG=1; results/cw5_pickdiag).
# Env: PY, MW, CWPY, JOBS (Meta-World tests at once, default 6), WORKERS (each one's, default 16), CHAINS (CausalWorld
# tests at once per arm, default 4), NEED_GB (memory free to start a Meta-World test, default 34).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}
C=results/boxc; mkdir -p $C/minds $C/models $C/dev $C/ml45 $C/logs
J=${JOBS:-6}; W=${WORKERS:-16}; NEED=${NEED_GB:-34}
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
[ -x "$CWPY" ] || bash scripts/check_causalworld.sh > $C/logs/cw_setup.log 2>&1        # CausalWorld's own Python 3.8
$CWPY -c "import causal_world" >> $C/logs/cw_setup.log 2>&1 || log "CausalWorld setup FAILED"
if [ ! -x "$MW" ]; then                                                               # Meta-World 3.1.1
  { command -v uv >/dev/null || pip install -q uv
    uv venv -q -p $PY --system-site-packages /tmp/mw312
    uv pip install -q --python $MW metaworld==3.1.1 packaging; } >> $C/logs/mw_setup.log 2>&1
fi
$MW -c "import metaworld, mujoco, torch" >> $C/logs/mw_setup.log 2>&1 || log "Meta-World setup FAILED"
T45=$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML45_V3['test']))")
log "setup done"
for a in "CW_LOCK_FROM=100 MU_PLACE=1 MU_NUDGE=0.25:PNL:cw5_lock_nudge" "CW_LOCK_FROM=100:PL0:cw5_lock_p"; do   # (3)
  env_=${a%%:*}; rest=${a#*:}; tag=${rest%%:*}; out=${rest#*:}
  ( CWPY=$CWPY TURN=0 ARM_ENV="$env_" TEST_ARGS="--lockbox" FINAL=50 TAG=$tag OUTD=$out CHAINS=${CHAINS:-4} \
      bash scripts/run_cw_turn_test.sh; log "CausalWorld lockbox $tag done" ) &
done
( CWPY=$CWPY TURN=0 ARM_ENV="CW_STEP_LOG=1" TASKS=picking SEEDS="0 1" TAG=PD OUTD=cw5_pickdiag CHAINS=2 \
    bash scripts/run_cw_turn_test.sh; log "picking's step log done" ) &                 # (4) OBS 5.243's diagnosis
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
JF=$C/jobs.txt; : > $JF                                                               # (1) and (2): Meta-World tests
ACT="MU_HONEST=1 MU_STRUCTURE=act MU_MOTOR=learned MU_REPEAT=1 MU_EVAL_BOTH=1 MU_JUMP=1 MU_MOTOR_PARTS=1"
for s in 0 1 2 3 4; do                                                                # ML45 first: the slower tasks
  echo "PJ45S_mp_s$s|env $ACT MU_EXPLAIN=both MU_SCHEMA=1 $MW scripts/dev_eval_mw.py --tasks $T45 --goals 10 --workers $W --mind $C/minds/P45_rel_s$s.pkl --models $C/models/L45_s$s --out $C/ml45/PJ45S_mp_s$s.txt --out-own $C/ml45/PJ45S_mp_own_s$s.txt" >> $JF
done
for s in 0 1 2 3 4 5 6 7 8 9; do
  echo "PJR_mp_s$s|env $ACT $MW scripts/dev_eval_mw.py --goals 20 --workers $W --mind $C/minds/P_s$s.pkl --models $C/models/L_s$s --out $C/dev/PJR_mp_s$s.txt --out-own $C/dev/PJR_mp_own_s$s.txt" >> $JF
done
while IFS='|' read -r name cmd; do
  while [ "$(alive)" -ge "$J" ] || [ "$(mem_free)" -lt "$NEED" ]; do sleep 20; done
  ( log "started $name"; if bash -c "$cmd > $C/logs/$name.log 2>&1"; then log "$name done"; else log "$name FAILED"; fi ) &
  sleep 20
done < $JF
wait
log "all done"; touch $C/done
