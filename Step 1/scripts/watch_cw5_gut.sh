#!/usr/bin/env bash
# On the Mac: follow run_queue_cw5_gut.sh on a box; at every poll pull what MU is and what it scored (the lives' minds
# and felt memories, the models, every test, log and report; never the play archives), and say when everything is done
# and pulled, so the box can be released.
#   bash "Step 1/scripts/watch_cw5_gut.sh" <ip> <port>
set -u
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
CO=${CW_OUT:-cw5_gut}; DST=${DST:-results/box_cw/$CO}; mkdir -p $DST   # (DST: one folder a box; CW_OUT: the queue's)
pull() {
  rsync -az -e "$SSH" --exclude 'play/' --include '*/' --include '*.json' --include '*.txt' --include '*.log' --include '*.pkl' \
        --include '*.pt' --include '*.ok' --include '*.failed' --exclude '*' \
        "root@$IP:~/igen_q/Step\ 1/results/$CO/" "$DST/" 2>/dev/null
  rsync -az -e "$SSH" "root@$IP:~/igen_q/Step\ 1/results/${CO}_stdout.txt" "$DST/" 2>/dev/null
}
first=1; fails=0
while true; do
  last=$($SSH root@"$IP" "tail -1 ~/igen_q/'Step 1'/results/$CO/logs/queue.log 2>/dev/null; ls ~/igen_q/'Step 1'/results/$CO/marks 2>/dev/null | grep -c '\.ok$'" 2>/dev/null | tr '\n' ' ')
  if [ -z "$last" ]; then
    fails=$((fails + 1)); echo "$(date +%H:%M:%S) (no answer, $fails)"
    [ $fails -ge 10 ] && { echo "no answer for 10 polls: check the box"; exit 1; }
  else
    fails=0; echo "$(date +%H:%M:%S) $last jobs done"
    [ $first = 1 ] && { echo "(first poll ok: the watcher works)"; first=0; }
    pull
    if $SSH root@"$IP" "test -f ~/igen_q/'Step 1'/results/${CO}_stage_ALL.done" 2>/dev/null; then
      pull; echo "ALL DONE and pulled into $DST: release the box now."; break
    fi
  fi
  sleep 180
done
