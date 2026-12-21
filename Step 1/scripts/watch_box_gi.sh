#!/usr/bin/env bash
# On the Mac: follow run_box_gi.sh (OBS 5.283) on box F; every 3 minutes pull its tests and logs, the grasp models and
# hands and the probes (results/cw5_grasp), and at the end every life's grasping play (MU's own experience), then say
# when all is pulled, so the box can be released. Run it under caffeinate -is.
#   bash "Step 1/scripts/watch_box_gi.sh" <ip> <port>
set -u
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=45 -o ServerAliveInterval=10"
D=results/box_f; mkdir -p $D
pull() {
  for a in cw5_gi_tests cw5_gi; do
    rsync -az -e "$SSH" --include '*/' --include '*.json' --include '*.txt' --include '*.log' --include '*.ok' --include 'done' \
          --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/$a/" "$D/$a/" 2>/dev/null
  done
  rsync -az -e "$SSH" --include '*/' --include '*.json' --include '*.txt' --include '*.log' --include '*.pt' --include '*.ok' \
        --include 'done*' --exclude 'play/***' --exclude 'grasp/***' --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/cw5_grasp/" "$D/cw5_grasp/" 2>/dev/null
}
fails=0
while true; do
  last=$($SSH root@"$IP" "tail -1 ~/igen_q/'Step 1'/results/cw5_gi/logs/queue.log 2>/dev/null" 2>/dev/null)
  if [ -z "$last" ]; then
    fails=$((fails + 1)); echo "$(date +%H:%M:%S) (no answer, $fails)"; [ $fails -ge 15 ] && { echo "no answer for 15 polls"; exit 1; }
  else
    fails=0; echo "$(date +%H:%M:%S) $last"; pull
    if $SSH root@"$IP" "test -f ~/igen_q/'Step 1'/results/cw5_gi/done" 2>/dev/null; then
      pull; rsync -az -e "$SSH" "root@$IP:~/igen_q/Step\ 1/results/cw5_grasp/grasp/" "$D/cw5_grasp/grasp/" 2>/dev/null
      echo "ALL DONE and pulled into $D: release the box once the scene probe's JSON is in too."; break
    fi
  fi
  sleep 180
done
