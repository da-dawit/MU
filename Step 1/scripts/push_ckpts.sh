#!/usr/bin/env bash
# Runs LOCALLY, BEFORE remote_queue.sh, for probe-only batches (math/15). Pushes trained checkpoints and run summaries:
#   bash "Step 1/scripts/push_ckpts.sh" <ip> <port> [src="Step 1/results/pem_remote/pem/runs"] [dest=pem_ckpt]
# remote_queue.sh's code sync excludes Step 1/results/, so the pushed files survive it.
set -euo pipefail
IP="$1"; PORT="$2"; HERE="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${3:-$HERE/results/pem_remote/pem/runs}"; DEST="${4:-pem_ckpt}"; KEY="${KEY:-$HOME/.ssh/vast_ed25519}"
SSH="ssh -i $KEY -o IdentitiesOnly=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new -p $PORT"
$SSH "root@$IP" "mkdir -p ~/igen_q/'Step 1'/results/$DEST/runs"
for i in 1 2 3; do
  rsync -az --partial --include '*/' --include 'vanilla_seed?.pt' --include 'vanilla_seed?.json' --exclude '*' \
    -e "$SSH" "$SRC/" "root@$IP:~/igen_q/Step\ 1/results/$DEST/runs/" && break || { echo "rsync attempt $i failed, retrying"; sleep 5; }
done
n=$($SSH "root@$IP" "ls ~/igen_q/'Step 1'/results/$DEST/runs/*/vanilla_seed?.pt 2>/dev/null | wc -l")
echo "on the box: $n checkpoints in results/$DEST/runs (expected 28)"
