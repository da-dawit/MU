#!/usr/bin/env bash
# OBS 5.234: OBS 5.219's designed-clip children (P, results/cw5_gut/lives/P_s*) tested again with MU_TURN=1 (a goal is a
# pose) on the development worlds of pushing and picking: the queue's own test command, the turn switched on, tag
# _PT. The comparison is their own tests without it (results/cw5_gut/tests/think_<task>_P_s<s>.json). On the box, from
# "Step 1":
#   nohup nice -n 5 bash scripts/run_cw_turn_test.sh > results/cw5_turn/stdout.txt 2>&1 &
# Env: SEEDS (default "0 1 2 3 4"), CHAINS (tests at once, default 3), NEED_GB (memory free to start one, default 40),
# TURN (default 1; OBS 5.235: 2), TAG (default PT; PT2), OUTD (default cw5_turn; cw5_turn2), ARM_ENV (more settings;
# OBS 5.237: TURN=0 ARM_ENV=MU_PLACE=1 TAG=PP OUTD=cw5_place), TEST_ARGS (more arguments to cw_think_test5.py;
# OBS 5.239: --hold_i 0.3), TASKS (default "pushing picking"), GDIR and LIFE (the lives tested: default
# results/cw5_gut and P; OBS 5.239's addendum: results/cw5_gut2 and PL), FINAL (worlds a protocol, default 20; the
# lockbox: FINAL=50 TEST_ARGS=--lockbox, CW_LOCK_FROM in ARM_ENV), MSEED (test each life with life MSEED's world and hand
# models, its own memory and gut: OBS 5.250).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
PY=${PY:-/venv/main/bin/python}; export CW_PY=${CWPY:-/tmp/cw38/bin/python}
TURN=${TURN:-1}; TAG=${TAG:-PT}; G=${GDIR:-results/cw5_gut}; LF=${LIFE:-P}; O=results/${OUTD:-cw5_turn}; mkdir -p $O/tests $O/logs $O/marks
SEEDS=${SEEDS:-"0 1 2 3 4"}; CH=${CHAINS:-3}; NEED=${NEED_GB:-40}
PROT=P0,P1,P2,P3,P4,P5,P6,P7,P8,P9,P10,P11
log() { echo "$(date -u +%H:%M:%S) $*" >> $O/logs/queue.log; }
mem_free() { awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo; }
one() {        # s task
  local s=$1 t=$2 name=test_${TAG}_$2_s$1
  [ -f $O/marks/$name.ok ] && return 0
  while [ "$(mem_free)" -lt "$NEED" ]; do sleep 30; done
  log "started $name"
  local ms=${MSEED:-$s}                                  # (MSEED: the models of another life, OBS 5.250's swap)
  if env MU_TURN=$TURN ${ARM_ENV:-} $PY scripts/cw_think_test5.py --task $t --protocols $PROT --final ${FINAL:-20} --model $G/models/s$ms/objworld.pt \
       --hand $G/models/s$ms/hand.pt --gut $G/lives/${LF}_s$s --plays $G/lives/${LF}_s$s/felt_memory.pkl --out $O/tests \
       --tag _${TAG}_s$s ${TEST_ARGS:-} > $O/logs/$name.txt 2>&1; then touch $O/marks/$name.ok; log "$name done"; else log "$name FAILED"; fi
}
log "P with MU_TURN=$TURN ${ARM_ENV:-} ${TEST_ARGS:-} (tag $TAG), seeds $SEEDS, $CH at once"
running=0
for t in ${TASKS:-pushing picking}; do
  for s in $SEEDS; do
    one $s $t & running=$((running + 1))
    if [ $running -ge $CH ]; then wait -n; running=$((running - 1)); fi
  done
done
wait
log "all done"; touch $O/done
