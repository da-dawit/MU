#!/usr/bin/env bash
# On the Mac: follow run_box_gp5.sh (OBS 5.281, lives 1-4) on box F; every 3 minutes pull its logs, models and checks, and at the
# end the grasping play itself (MU's own experience; the re-recorded play stays: its command and seeds remake it).
# Run it under caffeinate -is.
#   bash "Step 1/scripts/watch_box_gp5.sh" <ip> <port>
set -u
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=45 -o ServerAliveInterval=10"
D=results/box_f/cw5_grasp; mkdir -p $D
pull() {
  rsync -az -e "$SSH" --include '*/' --include '*.json' --include '*.txt' --include '*.log' --include '*.pt' --include 'done' \
        --exclude 'play/***' --exclude 'grasp/***' --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/cw5_grasp/" "$D/" 2>/dev/null
}
fails=0
while true; do
  last=$($SSH root@"$IP" "tail -1 ~/igen_q/'Step 1'/results/cw5_grasp/logs/queue5.log 2>/dev/null" 2>/dev/null)
  if [ -z "$last" ]; then
    fails=$((fails + 1)); echo "$(date +%H:%M:%S) (no answer, $fails)"; [ $fails -ge 15 ] && { echo "no answer for 15 polls"; exit 1; }
  else
    fails=0; echo "$(date +%H:%M:%S) $last"; pull
    if $SSH root@"$IP" "test -f ~/igen_q/'Step 1'/results/cw5_grasp/logs/done5" 2>/dev/null; then
      pull; rsync -az -e "$SSH" "root@$IP:~/igen_q/Step\ 1/results/cw5_grasp/grasp/" "$D/grasp/" 2>/dev/null
      echo "DONE and pulled into $D"; break
    fi
  fi
  sleep 180
done
