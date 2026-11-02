#!/usr/bin/env bash
# On the Mac: follow run_box_f5.sh on box F; every 3 minutes pull its tests and logs (OBS 5.269: P_turn, every step
# logged), and say when it is done and pulled. Run it under caffeinate -is.
#   bash "Step 1/scripts/watch_box_f5.sh" <ip> <port>
set -u
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=45 -o ServerAliveInterval=10"
D=results/box_f; mkdir -p $D
pull() {
  rsync -az -e "$SSH" --include '*/' --include '*.json' --include '*.txt' --include '*.log' --include '*.ok' --include 'done' \
        --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/cw5_practised_turn/" "$D/cw5_practised_turn/" 2>/dev/null
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include 'done' \
        --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/boxf5/" "$D/boxf5/" 2>/dev/null
}
fails=0
while true; do
  last=$($SSH root@"$IP" "tail -1 ~/igen_q/'Step 1'/results/boxf5/logs/queue.log 2>/dev/null" 2>/dev/null)
  if [ -z "$last" ]; then
    fails=$((fails + 1)); echo "$(date +%H:%M:%S) (no answer, $fails)"; [ $fails -ge 15 ] && { echo "no answer for 15 polls"; exit 1; }
  else
    fails=0; echo "$(date +%H:%M:%S) $last"; pull
    if $SSH root@"$IP" "test -f ~/igen_q/'Step 1'/results/boxf5/done" 2>/dev/null; then
      pull; echo "ALL DONE and pulled into $D: P_turn is in."; break
    fi
  fi
  sleep 180
done
