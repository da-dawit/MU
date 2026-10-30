#!/usr/bin/env bash
# On the Mac: pull box E's later runs every 3 minutes (tests and logs; traces), until every given run has its done file.
#   bash "Step 1/scripts/pull_box_e_extra.sh" <ip> <port> <run dir> [<run dir> ...]     (run dirs under results/)
set -u
IP=$1; PORT=$2; shift 2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=45 -o ServerAliveInterval=15"
D=results/box_e; mkdir -p $D
pull() {
  for a in "$@"; do
    rsync -az -e "$SSH" --include '*/' --include '*.json' --include '*.txt' --include '*.log' --include '*.ok' --include '*.npz' \
          --include 'done' --exclude '*' "root@$IP:~/igen_q/Step\ 1/results/$a/" "$D/$a/" 2>/dev/null
  done
}
fails=0
while true; do
  left=0
  for a in "$@"; do $SSH root@"$IP" "test -f ~/igen_q/'Step 1'/results/$a/done" 2>/dev/null || left=$((left + 1)); done
  if pull "$@"; then fails=0; else fails=$((fails + 1)); fi
  echo "$(date +%H:%M:%S) pulled; $left of $# runs still going"
  [ $left = 0 ] && { pull "$@"; echo "ALL DONE and pulled"; break; }
  [ $fails -ge 10 ] && { echo "no answer for 10 polls"; exit 1; }
  sleep 180
done
