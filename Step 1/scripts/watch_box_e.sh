#!/usr/bin/env bash
# On the Mac: follow run_box_e.sh on a box; every 3 minutes pull their tests and logs
# (OBS 5.249, 5.250), and say when all is done and pulled, so the box can be released. Run it under caffeinate -is.
#   bash "Step 1/scripts/watch_box_e.sh" <ip> <port>
set -u
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
D=results/box_e; mkdir -p $D
pull() {
  for a in cw5_lock_pl_ease cw5_lock_ease2 cw5_swap0 cw5_swap2 cw5_grip_rich cw5_push_rich cw5_ease_e cw5_lend cw5_recruit cw5_recruit_rich cw5_lend_rich; do
    rsync -az -e "$SSH" --include '*/' --include '*.json' --include '*.txt' --include '*.log' --include '*.ok' --include 'done' \
          --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/$a/" "$D/$a/" 2>/dev/null
  done
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include '*done' --exclude 'minds/***' \
        --exclude 'models/***' --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/boxe/" "$D/boxe/" 2>/dev/null
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include 'done' \
        --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/boxe2/" "$D/boxe2/" 2>/dev/null
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include 'done' \
        --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/boxe3/" "$D/boxe3/" 2>/dev/null
  rsync -az -e "$SSH" --include '*/' --include '*.npz' --include '*.log' --exclude '*' \
        "root@$IP:~/igen_q/Step\ 1/results/hps_trace/" "$D/hps_trace/" 2>/dev/null
}
fails=0
while true; do
  last=$($SSH root@"$IP" "tail -1 ~/igen_q/'Step 1'/results/boxe/logs/queue.log 2>/dev/null" 2>/dev/null)
  if [ -z "$last" ]; then
    fails=$((fails + 1)); echo "$(date +%H:%M:%S) (no answer, $fails)"; [ $fails -ge 10 ] && { echo "no answer for 10 polls"; exit 1; }
  else
    fails=0; echo "$(date +%H:%M:%S) $last"; pull
    if $SSH root@"$IP" "cd ~/igen_q/'Step 1'/results && test -f boxe/all_done && { test ! -d boxe2 || test -f boxe2/done; } && { test ! -d boxe3 || test -f boxe3/done; }" 2>/dev/null; then
      pull; echo "ALL DONE and pulled into $D: release the box now."; break
    fi
  fi
  sleep 180
done
