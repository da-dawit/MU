#!/usr/bin/env bash
# Runs LOCALLY. Syncs igen_emergent (code + docs, no results/checkpoints) to the box and runs remote_setup.sh.
# Usage: bash "Step 1/scripts/remote_deploy.sh" <ip> <port> [user=root] [key=~/.ssh/id_ed25519]
set -euo pipefail
IP="$1"; PORT="${2:-22}"; USER="${3:-root}"; KEY="${4:-$HOME/.ssh/vast_ed25519}"; RDIR="${5:-igen_emergent}"
SSH="ssh -i $KEY -o IdentitiesOnly=yes -p $PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
SRC="$(cd "$(dirname "$0")/../.." && pwd)"          # igen_emergent/
echo "== syncing $SRC -> $USER@$IP:~/$RDIR =="
if ! rsync -az --delete -e "$SSH" \
  --exclude 'Step 1/results/' --exclude 'wandb/' --exclude '*.pt' --exclude '*.npz' --exclude '__pycache__/' --exclude '.pytest_cache/' \
  "$SRC/" "$USER@$IP:~/$RDIR/"; then
  echo "rsync failed (macOS openrsync vs remote?); falling back to tar over ssh"
  tar -C "$SRC" --exclude='Step 1/results' --exclude='*.pt' --exclude='*.npz' --exclude='__pycache__' -czf - . | $SSH "$USER@$IP" "mkdir -p ~/$RDIR && tar -C ~/$RDIR -xzf -"
fi
echo "== remote setup =="
$SSH "$USER@$IP" "bash ~/$RDIR/'Step 1'/scripts/remote_setup.sh"
