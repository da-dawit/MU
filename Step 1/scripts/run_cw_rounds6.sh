#!/usr/bin/env bash
# OBS 5.227: are learned grips under-practised? G1L6, the grown learned-grip life with six rounds in its tasks instead
# of three (run_queue_cw5_gut.sh's G1L, everything else the same), tested on the development worlds of pushing and
# picking, beside that queue on the same box (its models; its tests of G1L are the comparison). On the box, from
# "Step 1", after the queue has its models and G1L tests:
#   nohup nice -n 10 bash scripts/run_cw_rounds6.sh > results/cw5_r6/stdout.txt 2>&1 &
# Env: SEEDS (default "0 1 2 3"), CHAINS (seeds at once, default 2: a life holds about 30 GB, a play 1-3 GB of disk),
# ROUNDS6 (default 6), NEED_GB (memory free to start a life or test, default 40).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
PY=${PY:-/venv/main/bin/python}; export CW_PY=${CWPY:-/tmp/cw38/bin/python}
G=results/cw5_gut; O=results/cw5_r6; mkdir -p $O/play $O/lives $O/tests $O/logs $O/marks
SEEDS=${SEEDS:-"0 1 2 3"}; CH=${CHAINS:-2}; R6=${ROUNDS6:-6}; NEED=${NEED_GB:-40}
PROT=P0,P1,P2,P3,P4,P5,P6,P7,P8,P9,P10,P11
log() { echo "$(date -u +%H:%M:%S) $*" >> $O/logs/queue.log; }
mem_free() {
  local max cur ina c avail
  avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
  if [ -f /sys/fs/cgroup/memory.max ] && [ "$(cat /sys/fs/cgroup/memory.max)" != max ]; then
    max=$(cat /sys/fs/cgroup/memory.max); cur=$(cat /sys/fs/cgroup/memory.current)
    ina=$(awk '/^inactive_file / {print $2}' /sys/fs/cgroup/memory.stat); c=$(( (max - cur + ina) / 1073741824 ))
    [ $c -lt $avail ] && avail=$c
  fi
  echo $avail
}
wait_mem() { while [ "$(mem_free)" -lt "$NEED" ]; do sleep 30; done; }
step() {       # name command: once (its .ok), logged
  local name=$1 cmd=$2
  [ -f $O/marks/$name.ok ] && return 0
  log "started $name (memory free $(mem_free) GB)"
  if bash -c "$cmd"; then touch $O/marks/$name.ok; log "$name done"; else log "$name FAILED (see $O/logs/$name.txt)"; return 1; fi
}
chain() {      # s: play (regenerated, as the queue's play_G), life G1L6, its two tests, the play removed
  local s=$1 ws=$((7000000 + 10000 * $1 + 5000))
  until [ -f $G/marks/models_s$s.ok ] && [ -f $G/marks/test_G1L_pushing_s$s.ok ] && [ -f $G/marks/test_G1L_picking_s$s.ok ]; do sleep 60; done
  step play_G_s$s "$PY scripts/collect_objects5.py --tasks pushing,picking,stacking2,pick_and_place --out $O/play/G_s$s --n 64 --worlds P10 --spaces A --episodes 40 --seed $((5150 + 100 * s)) --world_seed0 $((2000000 + 10000 * s)) > $O/logs/play_G_s$s.txt 2>&1 && $PY scripts/collect_objects5.py --tasks towers,general,creative_stacked_blocks --out $O/play/G_s$s --n 64 --worlds P10 --spaces A --episodes 20 --seed $((5150 + 100 * s)) --world_seed0 $((2000000 + 10000 * s)) >> $O/logs/play_G_s$s.txt 2>&1" || return 1
  wait_mem
  step life_G1L6_s$s "$PY scripts/cw_think_life5.py --mind gut --tasks pushing,picking --workers 64 --rounds $R6 --model $G/models/s$s/objworld.pt --hand $G/models/s$s/hand.pt --hold_i 0 --tilt_grip 0 --grip learned --play_tasks pushing,picking --grip_play 3 --out $O/lives/G1L6_s$s --plays $O/play/G_s$s --seed $s --world_seed0 $ws > $O/logs/life_G1L6_s$s.txt 2>&1 && test -f $O/lives/G1L6_s$s/gut_mind.pkl" || return 1
  rm -r -- $O/play/G_s$s 2>/dev/null; log "play G_s$s removed (disk)"
  for task in pushing picking; do
    wait_mem
    step test_G1L6_${task}_s$s "$PY scripts/cw_think_test5.py --task $task --protocols $PROT --final 20 --model $G/models/s$s/objworld.pt --hand $G/models/s$s/hand.pt --gut $O/lives/G1L6_s$s --plays $O/lives/G1L6_s$s/felt_memory.pkl --out $O/tests --tag _G1L6_s$s > $O/logs/test_G1L6_${task}_s$s.txt 2>&1"
  done
}
log "G1L6 (rounds $R6) for seeds $SEEDS, $CH at once"
set -- $SEEDS; running=0
for s in "$@"; do
  chain $s & running=$((running + 1))
  if [ $running -ge $CH ]; then wait -n; running=$((running - 1)); fi
done
wait
log "all done"; touch $O/done
