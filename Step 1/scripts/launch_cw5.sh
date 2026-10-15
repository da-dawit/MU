#!/usr/bin/env bash
# On the Mac: the code onto a box, then start a queue (default run_queue_cw5_next.sh: setup, smoke, S2; OBS 5.121).
#   bash "Step 1/scripts/launch_cw5.sh" <ip> <port> [queue]   then: bash "Step 1/scripts/watch_cw2.sh" <ip> <port> NEXT
#   S3 later, on the same box:  bash "Step 1/scripts/launch_cw5.sh" <ip> <port> run_queue_cw5_s3.sh
set -eu
IP=$1; PORT=$2; Q=${3:-run_queue_cw5_next.sh}; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
BAD_HOSTS="81.166.173.12"            # lost SSH under test load twice (2026-10-11, 2026-10-16): OBS 5.140-5.141
case " $BAD_HOSTS " in *" $IP "*) [ "${FORCE:-0}" = 1 ] || { echo "refusing $IP: a host that failed before (FORCE=1 overrides)"; exit 1; };; esac
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
$SSH root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "root@$IP:~/igen_q/Step\ 1/"
[ -f results/box_cw/cw_life/model.pt ] && $SSH root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results/cw_life_best" && \
  rsync -az -e "$SSH" results/box_cw/cw_life/model.pt "root@$IP:~/igen_q/Step\ 1/results/cw_life_best/"   # 0.892 life
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (nohup bash scripts/$Q > results/cw_queue5_stdout.txt 2>&1 < /dev/null &) && sleep 5 && cat results/cw_queue5.log 2>/dev/null; nvidia-smi --query-gpu=name --format=csv,noheader; free -g | sed -n 2p"
echo "$Q started on $IP:$PORT; now: bash \"Step 1/scripts/watch_cw2.sh\" $IP $PORT <final stage>"
