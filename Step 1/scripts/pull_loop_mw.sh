#!/usr/bin/env bash
# On the Mac: pull a box folder's results every few minutes until its done-marker appears, then once more with the
# extra folders (minds, models) given. The box can stop when its credits run out, so nothing waits for the end.
#   bash "Step 1/scripts/pull_loop_mw.sh" <ip> <port> <remote dir under ~/igen_q2/Step 1/results> <local dir> [extra remote dirs...]
set -u
IP=$1; PORT=$2; RD=$3; LD=$4; shift 4; KEY="$HOME/.ssh/vast_ed25519"
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
REMOTE="root@$IP:~/igen_q2/Step\ 1/results"
mkdir -p "$LD"
while true; do
  rsync -az -e "$SSH" --include '*/' --include '*.txt' --include '*.log' --include '*.json' --exclude '*' "$REMOTE/$RD/" "$LD/" 2>/dev/null
  if $SSH root@"$IP" "test -f ~/igen_q2/'Step 1'/results/$RD/done" 2>/dev/null; then
    rsync -az -e "$SSH" "$REMOTE/$RD/" "$LD/" 2>/dev/null
    for x in "$@"; do mkdir -p "$LD/../$(basename $x)"; rsync -az -e "$SSH" "$REMOTE/$x/" "$LD/../$(basename $x)/" 2>/dev/null || echo "pull of $x failed"; done
    echo "$(date +%H:%M:%S) $RD done and pulled into $LD"; break
  fi
  sleep 240
done
