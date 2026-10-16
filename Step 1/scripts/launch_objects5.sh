#!/usr/bin/env bash
# On the Mac: the code and the committee mind (cw_life5_g0p) onto a new box, then run_queue_cw5_objects.sh.
#   bash "Step 1/scripts/launch_objects5.sh" <ip> <port>
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
BAD_HOSTS="81.166.173.12"            # lost SSH under test load twice (2026-10-11, 2026-10-16): OBS 5.140-5.141
case " $BAD_HOSTS " in *" $IP "*) [ "${FORCE:-0}" = 1 ] || { echo "refusing $IP: a host that failed before (FORCE=1 overrides)"; exit 1; };; esac
G=results/box_cw/cw_life5_g0p
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
$SSH root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results/cw_life5_g0p"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "root@$IP:~/igen_q/Step\ 1/"
rsync -az -e "$SSH" "$G"/mind4.pt "$G"/model.pt "$G"/memory_caregiver.pkl "$G"/history.json "$G"/log.txt "$G"/test5_*.json \
      "root@$IP:~/igen_q/Step\ 1/results/cw_life5_g0p/"
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (nohup bash scripts/run_queue_cw5_objects.sh > results/cw_queue5_stdout.txt 2>&1 < /dev/null &) && sleep 5 && cat results/cw_queue5.log 2>/dev/null; nvidia-smi --query-gpu=name --format=csv,noheader; nproc; free -g | sed -n 2p"
echo "objects5 started on $IP:$PORT; now: bash \"Step 1/scripts/watch_cw2.sh\" $IP $PORT NEXT"
