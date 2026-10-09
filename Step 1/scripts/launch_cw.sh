#!/usr/bin/env bash
# On the Mac: put the code on a fresh box and start the CausalWorld queue (OBS 5.95). Then run watch_cw.sh.
#   bash "Step 1/scripts/launch_cw.sh" <ip> <port>
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
$SSH root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "root@$IP:~/igen_q/Step\ 1/"
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (nohup bash scripts/run_queue_cw.sh > results/cw_queue_stdout.txt 2>&1 < /dev/null &) && sleep 5 && cat results/cw_queue.log"
echo "queue started on $IP:$PORT; now: bash \"Step 1/scripts/watch_cw.sh\" $IP $PORT"
