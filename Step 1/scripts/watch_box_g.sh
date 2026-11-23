#!/usr/bin/env bash
# On the Mac: follow run_box_g.sh; every 2 minutes pull its tests, recorded practice and logs, and say when all is pulled,
# so the box can be released. Run it under caffeinate -is.
#   bash "Step 1/scripts/watch_box_g.sh" <ip> <port>
set -u
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
RS="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=45 -o ServerAliveInterval=10"
D=results/box_g; mkdir -p $D
pull() {
  for a in cw5_rs cw5_felt cw5_ablate boxg; do
    rsync -az -e "$RS" --include '*/' --include '*.json' --include '*.txt' --include '*.log' --include '*.ok' --include 'done' \
          --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/$a/" "$D/$a/" 2>/dev/null
  done
}
fails=0
while true; do
  last=$(ssh -p "$PORT" -i "$KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=45 -o BatchMode=yes root@"$IP" "tail -1 ~/igen_q/'Step 1'/results/boxg/logs/queue.log 2>/dev/null" 2>/dev/null)
  if [ -z "$last" ]; then
    fails=$((fails + 1)); echo "$(date +%H:%M:%S) (no answer, $fails)"; [ $fails -ge 15 ] && { echo "no answer for 15 polls"; exit 1; }
  else
    fails=0; echo "$(date +%H:%M:%S) $last"; pull
    if ssh -p "$PORT" -i "$KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=45 -o BatchMode=yes root@"$IP" "test -f ~/igen_q/'Step 1'/results/boxg/done" 2>/dev/null; then
      pull; echo "ALL DONE and pulled into $D: release the box now."; break
    fi
  fi
  sleep 120
done
