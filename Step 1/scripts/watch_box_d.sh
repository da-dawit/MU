#!/usr/bin/env bash
# On the Mac: follow run_box_d.sh on a box; every 3 minutes pull its tests and logs (OBS 5.244), and say when all is
# done and pulled, so the box can be released. Run it under caffeinate -is.
#   bash "Step 1/scripts/watch_box_d.sh" <ip> <port>
set -u
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
D=results/box_d; mkdir -p $D
pull() {
  for a in cw5_reflex cw5_reflex_diag cw5_reflex_nudge cw5_pl_nudge; do
    rsync -az -e "$SSH" --include '*/' --include '*.json' --include '*.txt' --include '*.log' --include '*.ok' --include 'done' \
          --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/$a/" "$D/$a/" 2>/dev/null
  done
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include 'done' \
        --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/boxd/" "$D/boxd/" 2>/dev/null
}
fails=0
while true; do
  last=$($SSH root@"$IP" "tail -1 ~/igen_q/'Step 1'/results/boxd/logs/queue.log 2>/dev/null" 2>/dev/null)
  if [ -z "$last" ]; then
    fails=$((fails + 1)); echo "$(date +%H:%M:%S) (no answer, $fails)"; [ $fails -ge 10 ] && { echo "no answer for 10 polls"; exit 1; }
  else
    fails=0; echo "$(date +%H:%M:%S) $last"; pull
    if $SSH root@"$IP" "test -f ~/igen_q/'Step 1'/results/boxd/done" 2>/dev/null; then
      pull; echo "ALL DONE and pulled into $D: release the box now."; break
    fi
  fi
  sleep 180
done
