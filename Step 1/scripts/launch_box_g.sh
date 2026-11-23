#!/usr/bin/env bash
# On the Mac: the code and what run_box_g.sh needs onto a box. Write ~/.wandb_env on the box first. Uploaded: PV2's
# practised lives (results/box_f/cw5_practice_v2, with their models) and the life models (results/box_cw/cw5_gut_r).
#   bash "Step 1/scripts/launch_box_g.sh" <ip> <port>           (FORCE=1 for a host that failed before)
#   then: caffeinate -is bash "Step 1/scripts/watch_box_g.sh" <ip> <port>
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
BAD_HOSTS="81.166.173.12"
case " $BAD_HOSTS " in *" $IP "*) [ "${FORCE:-0}" = 1 ] || { echo "refusing $IP: a host that failed before (FORCE=1 overrides)"; exit 1; };; esac
RS="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
R="root@$IP:~/igen_q/Step\ 1"
ssh -p "$PORT" -i "$KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=20 root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results/cw5_gut/models ~/igen_q/'Step 1'/results/cw5_practice_v2/lives ~/igen_q/'Step 1'/results/cw5_practice_v2/models"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' -e "$RS" ./ "$R/"
for s in 0 1 2 3 4; do
  rsync -az -e "$RS" results/box_cw/cw5_gut_r/models/s$s "$R/results/cw5_gut/models/"
  rsync -az -e "$RS" results/box_f/cw5_practice_v2/lives/P_s$s "$R/results/cw5_practice_v2/lives/"
  ssh -p "$PORT" -i "$KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=20 root@"$IP" "cd ~/igen_q/'Step 1' && ln -sfn \"\$(pwd)/results/cw5_gut/models/s$s\" results/cw5_practice_v2/models/s$s"
done
ssh -p "$PORT" -i "$KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=20 root@"$IP" "cd ~/igen_q/'Step 1' && mkdir -p results/boxg/logs && (nohup bash scripts/run_box_g.sh > results/boxg/logs/stdout.txt 2>&1 < /dev/null &) && sleep 3 && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; cat results/boxg/logs/queue.log 2>/dev/null"
echo "run_box_g.sh started on $IP:$PORT; now: caffeinate -is bash \"Step 1/scripts/watch_box_g.sh\" $IP $PORT"
