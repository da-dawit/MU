#!/usr/bin/env bash
# On the Mac: follow run_queue_mw_learned.sh on the box; pull the results at every poll, and at the end the minds, each
# life's models and its recorded experience; say when everything is pulled and the box can be released.
#   bash "Step 1/scripts/watch_mw_learned.sh" <ip> <port>
set -u
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"; RD=${RDIR:-igen_q}   # (the folder on the box)
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
DST=results/box_mw/mw_learned; mkdir -p "$DST"
pull() {
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.json' --include '*.log' --exclude '*' \
        "root@$IP:~/$RD/Step\ 1/results/" results/box_mw/ 2>/dev/null
}
first=1
while true; do
  stages=$($SSH root@"$IP" "ls ~/$RD/'Step 1'/results/ 2>/dev/null | grep -c 'mwl_stage_.*done'" 2>/dev/null || echo "?")
  last=$($SSH root@"$IP" "tail -1 ~/$RD/'Step 1'/results/mwl_queue.log 2>/dev/null" 2>/dev/null || echo "(no answer)")
  echo "$(date +%H:%M:%S) stages done: $stages; $last"
  [ $first = 1 ] && { echo "(first poll ok: the watcher works)"; first=0; }
  pull
  if $SSH root@"$IP" "test -f ~/$RD/'Step 1'/results/mwl_stage_MW.done" 2>/dev/null; then
    pull
    for d in minds models data; do
      rsync -az -e "$SSH" "root@$IP:~/$RD/Step\ 1/results/mw_learned/$d/" "$DST/$d/" 2>/dev/null || echo "pull of $d failed"
    done
    echo "ALL DONE and pulled into $DST (minds, models, data too): release the box now."; break
  fi
  sleep 120
done
