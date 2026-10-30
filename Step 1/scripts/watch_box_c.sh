#!/usr/bin/env bash
# On the Mac: follow run_box_c.sh on a box; every 3 minutes pull its tests and logs (Meta-World's and CausalWorld's),
# and say when all is done and pulled, so the box can be released. Run it under caffeinate -is.
#   bash "Step 1/scripts/watch_box_c.sh" <ip> <port>
set -u
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
D=results/box_c; mkdir -p $D
pull() {
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include 'done' --exclude 'minds/***' \
        --exclude 'models/***' --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/boxc/" "$D/boxc/" 2>/dev/null
  for a in cw5_lock_nudge cw5_lock_p cw5_pickdiag; do
    rsync -az -e "$SSH" --include '*/' --include '*.json' --include '*.txt' --include '*.log' --include '*.ok' --include 'done' \
          --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/$a/" "$D/$a/" 2>/dev/null
  done
}
fails=0
while true; do
  last=$($SSH root@"$IP" "tail -1 ~/igen_q/'Step 1'/results/boxc/logs/queue.log 2>/dev/null" 2>/dev/null)
  if [ -z "$last" ]; then
    fails=$((fails + 1)); echo "$(date +%H:%M:%S) (no answer, $fails)"; [ $fails -ge 10 ] && { echo "no answer for 10 polls"; exit 1; }
  else
    fails=0; echo "$(date +%H:%M:%S) $last"; pull
    if $SSH root@"$IP" "test -f ~/igen_q/'Step 1'/results/boxc/done && test -f ~/igen_q/'Step 1'/results/cw5_lock_nudge/done && test -f ~/igen_q/'Step 1'/results/cw5_lock_p/done && test -f ~/igen_q/'Step 1'/results/cw5_pickdiag/done" 2>/dev/null; then
      pull; echo "ALL DONE and pulled into $D: release the box now."; break
    fi
  fi
  sleep 180
done
