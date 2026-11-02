#!/usr/bin/env bash
# On the Mac: the code onto box F (already staged by launch_box_f.sh) and run_box_f2.sh started beside run_box_f.sh
# (OBS 5.266). The code changed since is identical with its switches off (check_cw_slide a).
#   [CHAINS=] bash "Step 1/scripts/launch_box_f2.sh" <ip> <port>;   then: bash "Step 1/scripts/watch_box_f2.sh" <ip> <port>
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
R="root@$IP:~/igen_q/Step\ 1"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "$R/"
QENV=""; [ -n "${CHAINS:-}" ] && QENV="CHAINS='$CHAINS'"
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (env $QENV nohup bash scripts/run_box_f2.sh > results/boxf2_stdout.txt 2>&1 < /dev/null &) && sleep 3 && cat results/boxf2/logs/queue.log"
echo "run_box_f2.sh started on $IP:$PORT; now: bash \"Step 1/scripts/watch_box_f2.sh\" $IP $PORT"
