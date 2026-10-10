#!/usr/bin/env bash
# On the Mac: code + the saved v2.3 model onto a fresh box, then start run_queue_cw2.sh (OBS 5.109).
#   bash "Step 1/scripts/launch_cw2.sh" <ip> <port>      then: bash "Step 1/scripts/watch_cw.sh" <ip> <port>
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
$SSH root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results/cw_v23"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "root@$IP:~/igen_q/Step\ 1/"
rsync -az -e "$SSH" results/box_cw/cw_v23/model.pt "root@$IP:~/igen_q/Step\ 1/results/cw_v23/model.pt"
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (nohup bash scripts/run_queue_cw2.sh > results/cw_queue2_stdout.txt 2>&1 < /dev/null &) && sleep 5 && cat results/cw_queue2.log 2>/dev/null; nvidia-smi --query-gpu=name --format=csv,noheader; free -g | sed -n 2p"
echo "queue started on $IP:$PORT; now: bash \"Step 1/scripts/watch_cw.sh\" $IP $PORT"
