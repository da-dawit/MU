#!/usr/bin/env bash
# Runs LOCALLY. Shows progress and pulls results (json + criteria + probes + aggregate, no checkpoints/traces) back.
# Usage: bash "Step 1/scripts/remote_status.sh" <ip> <port> [user=root] [key=~/.ssh/id_ed25519]
set -euo pipefail
IP="$1"; PORT="${2:-22}"; USER="${3:-root}"; KEY="${4:-$HOME/.ssh/vast_ed25519}"
SSH="ssh -i $KEY -o IdentitiesOnly=yes -p $PORT -o StrictHostKeyChecking=accept-new"
DST="$(cd "$(dirname "$0")/.." && pwd)/results/sweep1_remote"
$SSH "$USER@$IP" 'cd ~/igen_emergent/"Step 1"; echo "== finished runs =="; ls results/sweep1/*/*.json 2>/dev/null | grep -v -E "criteria|probes" | wc -l; echo "== running =="; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; tmux ls 2>/dev/null; echo "== last log lines =="; tail -n 2 results/sweep1/logs/*.log 2>/dev/null | tail -30'
mkdir -p "$DST"
rsync -az -e "$SSH" --include '*/' --include '*.json' --include '*.log' --exclude '*' "$USER@$IP:~/igen_emergent/Step\ 1/results/sweep1/" "$DST/" && echo "results synced to $DST"
