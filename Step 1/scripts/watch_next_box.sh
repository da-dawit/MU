#!/usr/bin/env bash
# On the Mac: follow run_next_box.sh on a box; every 3 minutes pull what it made (the nudge's and the hold's tests and logs; the
# rebuilt schema minds, the box-close traces and logs), and say when all is done and pulled, so the box can be
# released. Run it under caffeinate -is.
#   bash "Step 1/scripts/watch_next_box.sh" <ip> <port>
set -u
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
D=results/box_next; mkdir -p $D
pull() {
  for a in cw5_nudge cw5_hold cw5_both cw5_hold_pl; do
    rsync -az -e "$SSH" --include '*/' --include '*.json' --include '*.txt' --include '*.log' --include '*.ok' --include 'done' \
          --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/$a/" "$D/$a/" 2>/dev/null
  done
  rsync -az -e "$SSH" --include '*/' --include '*.npz' --include '*.pkl' --include '*.txt' --include '*.log' --include 'done' \
        --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/next/" "$D/next/" 2>/dev/null
}
fails=0
while true; do
  last=$($SSH root@"$IP" "tail -1 ~/igen_q/'Step 1'/results/next/logs/queue.log 2>/dev/null" 2>/dev/null)
  if [ -z "$last" ]; then
    fails=$((fails + 1)); echo "$(date +%H:%M:%S) (no answer, $fails)"; [ $fails -ge 10 ] && { echo "no answer for 10 polls"; exit 1; }
  else
    fails=0; echo "$(date +%H:%M:%S) $last"; pull
    if $SSH root@"$IP" "test -f ~/igen_q/'Step 1'/results/next/done" 2>/dev/null; then
      pull; echo "ALL DONE and pulled into $D: release the box now."; break
    fi
  fi
  sleep 180
done
