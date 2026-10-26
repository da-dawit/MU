#!/usr/bin/env bash
# On the Mac: follow run_queue_mw_box4.sh; pull its results at every poll (the box may stop when its credits run out),
# the generations' minds as they are built
# and the new minds at the end; say when everything is pulled and the box can be released.
#   bash "Step 1/scripts/watch_mw_box4.sh" <ip> <port>
set -u
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
DST=results/box_mw/box4; mkdir -p "$DST"
pull() {
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include '*.json' --include '*.npz' --include 'done' --exclude 'minds/***' \
        --exclude 'models/***' --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/box4/" "$DST/" 2>/dev/null
  rsync -az -e "$SSH" "root@$IP:~/igen_q/Step\ 1/results/box4_queue.log" "$DST/" 2>/dev/null
  mkdir -p "$DST/minds"; rsync -az -e "$SSH" --include 'G3_s*' --include 'G4_s*' --exclude '*' \
        "root@$IP:~/igen_q/Step\ 1/results/box4/minds/" "$DST/minds/" 2>/dev/null    # (built minds as they come)
}
first=1
while true; do
  last=$($SSH root@"$IP" "tail -1 ~/igen_q/'Step 1'/results/box4_queue.log 2>/dev/null" 2>/dev/null || echo "(no answer)")
  echo "$(date +%H:%M:%S) $last"
  [ $first = 1 ] && { echo "(first poll ok: the watcher works)"; first=0; }
  pull
  if $SSH root@"$IP" "test -f ~/igen_q/'Step 1'/results/box4_stage_MW.done" 2>/dev/null; then
    pull
    rsync -az -e "$SSH" --include 'G3_s*' --include 'G4_s*' --exclude '*' \
          "root@$IP:~/igen_q/Step\ 1/results/box4/minds/" "$DST/minds/" 2>/dev/null || echo "pull of minds failed"
    echo "ALL DONE and pulled into $DST (new minds too): release the box now."; break
  fi
  sleep 180
done
