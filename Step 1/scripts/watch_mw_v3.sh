#!/usr/bin/env bash
# On the Mac: follow run_queue_mw_v3.sh on the box; pull the small files at every poll, the minds and models as soon as
# they exist, the data at the end, and say when everything is pulled and the box can be released.
#   bash "Step 1/scripts/watch_mw_v3.sh" <ip> <port>
set -u
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
DST=results/box_mw/mw_v3; mkdir -p "$DST"
pull() {
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.json' --include '*.log' --exclude '*' \
        "root@$IP:~/igen_q/Step\ 1/results/" results/box_mw/ 2>/dev/null
  rsync -az -e "$SSH" --exclude 'data/' --exclude 'dev_models/' "root@$IP:~/igen_q/Step\ 1/results/mw_v3/" "$DST/" 2>/dev/null || true
}
first=1
while true; do
  stages=$($SSH root@"$IP" "ls ~/igen_q/'Step 1'/results/ 2>/dev/null | grep -c 'mw3_stage_.*done'" 2>/dev/null || echo "?")
  last=$($SSH root@"$IP" "tail -1 ~/igen_q/'Step 1'/results/mw3_queue.log 2>/dev/null" 2>/dev/null || echo "(no answer)")
  echo "$(date +%H:%M:%S) stages done: $stages; $last"
  [ $first = 1 ] && { echo "(first poll ok: the watcher works)"; first=0; }
  pull
  if $SSH root@"$IP" "test -f ~/igen_q/'Step 1'/results/mw3_stage_MW.done" 2>/dev/null; then
    pull; rsync -az -e "$SSH" "root@$IP:~/igen_q/Step\ 1/results/mw_v3/data/" "$DST/data/" 2>/dev/null || true
    echo "ALL DONE and pulled into $DST: release the box now."; break
  fi
  sleep 120
done
