#!/usr/bin/env bash
# Runs LOCALLY. Starts the sweep on the box inside tmux so it survives disconnects.
# Usage: bash "Step 1/scripts/remote_launch.sh" <ip> <port> [parallel=6] [user=root] [key=~/.ssh/id_ed25519]
set -euo pipefail
IP="$1"; PORT="${2:-22}"; PAR="${3:-6}"; USER="${4:-root}"; KEY="${5:-$HOME/.ssh/vast_ed25519}"
SSH="ssh -i $KEY -o IdentitiesOnly=yes -p $PORT -o StrictHostKeyChecking=accept-new"
$SSH "$USER@$IP" "cd ~/igen_emergent/'Step 1' && tmux new-session -d -s sweep 'bash scripts/launch_sweep.sh $PAR cuda results/sweep1 2>&1 | tee results/sweep1_launch.log' && echo 'sweep started in tmux session: sweep'"
