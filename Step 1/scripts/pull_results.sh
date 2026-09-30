#!/usr/bin/env bash
# Runs LOCALLY. Pull EVERYTHING of a finished box batch (json, logs, verdict, .pt checkpoints, .npz traces):
#   bash "Step 1/scripts/pull_results.sh" <ip> <port> <tag>      e.g.  ... 1.2.3.4 40396 core
# The W&B upload skips .pt/.npz, and every post-hoc analysis needs them. Resumable; verifies counts at the end.
set -euo pipefail
IP="$1"; PORT="$2"; TAG="$3"; KEY="${4:-$HOME/.ssh/vast_ed25519}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"          # Step 1/
DEST="$HERE/results/${TAG}_remote/$TAG"; mkdir -p "$DEST"
for i in 1 2 3; do
  rsync -az --partial -e "ssh -i $KEY -o IdentitiesOnly=yes -o ConnectTimeout=20 -p $PORT" \
    "root@$IP:~/igen_q/Step\ 1/results/$TAG/" "$DEST/" && break || { echo "rsync attempt $i failed, retrying"; sleep 5; }
done
rsync -az -e "ssh -i $KEY -o IdentitiesOnly=yes -p $PORT" "root@$IP:~/igen_q/Step\ 1/results/queue.log" "$HERE/results/${TAG}_remote/" || true
echo "pulled $(du -sh "$DEST" | cut -f1) to $DEST"
for a in "$DEST"/runs/*/; do
  printf "%-22s runs %2d  probes %2d  ckpt %2d  traces %2d\n" "$(basename "$a")" \
    "$(ls "$a" | grep -c '_seed[0-9]*\.json$')" "$(ls "$a" | grep -c '_probes\.json$')" "$(ls "$a" | grep -c '\.pt$')" "$(ls "$a" | grep -c '_traces\.npz$')"
done
[ -f "$DEST/verdict.txt" ] && echo "verdict present" || echo "WARNING: no verdict.txt"
