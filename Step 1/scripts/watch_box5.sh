#!/usr/bin/env bash
# On the Mac: follow box5 (MU tests, ML10, the fair comparison); pull every result at every poll, built minds and ML10's
# models as they come; say when everything is done and pulled, so the box can be released.
#   [ONLY=box5] bash "Step 1/scripts/watch_box5.sh" <ip> <port>
set -u
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
DST=results/box_mw; mkdir -p $DST/box5 $DST/ml10 $DST/baselines_fair
pull() {
  for d in box5 ml10; do
    rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include '*.json' --include '*.ok' --include '*.failed' \
          --include 'minds/G*.pkl' --include 'minds/P_rel*.pkl' --include 'minds/*10_s*.pkl' --include 'models/**.pt' \
          --exclude 'data/***' --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/$d/" "$DST/$d/" 2>/dev/null
    rsync -az -e "$SSH" "root@$IP:~/igen_q/Step\ 1/results/${d}_queue.log" "$DST/$d/" 2>/dev/null
  done
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include '*.jsonl' --exclude '*' \
        "root@$IP:~/igen_q/Step\ 1/results/baselines_fair/" "$DST/baselines_fair/" 2>/dev/null
}
first=1
while true; do
  last=$($SSH root@"$IP" "cd ~/igen_q/'Step 1'/results && echo \"\$(tail -1 box5_queue.log 2>/dev/null) | ml10: \$(tail -1 ml10_queue.log 2>/dev/null) | baselines: \$(tail -1 baselines_fair/queue.log 2>/dev/null)\"" 2>/dev/null || echo "(no answer)")
  echo "$(date +%H:%M:%S) $last"
  [ $first = 1 ] && { echo "(first poll ok: the watcher works)"; first=0; }
  pull
  if [ "${ONLY:-all}" = box5 ] && $SSH root@"$IP" "test -f ~/igen_q/'Step 1'/results/box5_stage_MW.done" 2>/dev/null; then
    pull; echo "ALL DONE and pulled into $DST/box5: release the box now."; break
  fi
  if $SSH root@"$IP" "cd ~/igen_q/'Step 1'/results && test -f box5_stage_MW.done && test -f ml10_stage_MW.done && { test -f baselines_fair/done || grep -q 'stopped before the runs' baselines_fair/queue.log; }" 2>/dev/null; then
    pull; echo "ALL DONE and pulled into $DST/{box5,ml10,baselines_fair}: release the box now."; break
  fi
  sleep 180
done
