#!/usr/bin/env bash
# On the Mac: follow run_box_d.sh (and run_box_d2.sh, the rich picking log, run_box_c2.sh, if started) on a box; every 3 minutes pull their tests and logs
# (OBS 5.244 and its addendum), and say when all is done and pulled, so the box can be released. Run it under caffeinate -is.
#   bash "Step 1/scripts/watch_box_d.sh" <ip> <port>
set -u
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
D=results/box_d; mkdir -p $D
pull() {
  for a in cw5_reflex cw5_reflex_diag cw5_reflex_nudge cw5_pl_nudge cw5_lock_reflex_nudge cw5_lock_nudge2 cw5_pick_rich cw5_ease cw5_ease_rich cw5_lock_ease cw5_lock_reflex_nudge2 cw5_pl_ease; do
    rsync -az -e "$SSH" --include '*/' --include '*.json' --include '*.txt' --include '*.log' --include '*.ok' --include 'done' \
          --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/$a/" "$D/$a/" 2>/dev/null
  done
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include 'done' \
        --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/boxd/" "$D/boxd/" 2>/dev/null
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include 'done' \
        --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/boxd2/" "$D/boxd2/" 2>/dev/null
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include 'done' \
        --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/boxc2/" "$D/boxc2/" 2>/dev/null
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include 'done' \
        --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/boxc3/" "$D/boxc3/" 2>/dev/null
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include 'done' \
        --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/boxc4/" "$D/boxc4/" 2>/dev/null
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include 'done' \
        --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/boxc5/" "$D/boxc5/" 2>/dev/null
}
fails=0
while true; do
  last=$($SSH root@"$IP" "tail -1 ~/igen_q/'Step 1'/results/boxd/logs/queue.log 2>/dev/null" 2>/dev/null)
  if [ -z "$last" ]; then
    fails=$((fails + 1)); echo "$(date +%H:%M:%S) (no answer, $fails)"; [ $fails -ge 10 ] && { echo "no answer for 10 polls"; exit 1; }
  else
    fails=0; echo "$(date +%H:%M:%S) $last"; pull
    if $SSH root@"$IP" "cd ~/igen_q/'Step 1'/results && test -f boxd/done && { test ! -d boxd2 || test -f boxd2/done; } && { test ! -d cw5_pick_rich || test -f cw5_pick_rich/done; } && { test ! -d boxc2 || test -f boxc2/done; } && { test ! -d boxc3 || test -f boxc3/done; } && { test ! -d boxc4 || test -f boxc4/done; } && { test ! -d cw5_pl_ease || test -f cw5_pl_ease/done; } && { test ! -d boxc5 || test -f boxc5/done; }" 2>/dev/null; then
      pull; echo "ALL DONE and pulled into $D: release the box now."; break
    fi
  fi
  sleep 180
done
