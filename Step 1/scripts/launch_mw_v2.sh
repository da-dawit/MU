#!/usr/bin/env bash
# On the Mac: the code onto a new box, then run_queue_mw_v2.sh (the second learned-model run, ADR-E65; FINAL=1 also runs ML45 test).
# Write ~/.wandb_env on the box first (never printed).
#   bash "Step 1/scripts/launch_mw_learn.sh" <ip> <port>
#   then: bash "Step 1/scripts/watch_mw_v2.sh" <ip> <port>      (pulls each stage as it ends; says when to release the box)
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
BAD_HOSTS="81.166.173.12"            # lost SSH under test load twice (2026-10-11, 2026-10-16): OBS 5.140-5.141
case " $BAD_HOSTS " in *" $IP "*) [ "${FORCE:-0}" = 1 ] || { echo "refusing $IP: a host that failed before (FORCE=1 overrides)"; exit 1; };; esac
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
$SSH root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results/mw_v2"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "root@$IP:~/igen_q/Step\ 1/"
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (FINAL=${FINAL:-0} nohup bash scripts/run_queue_mw_v2.sh > results/mw_queue_stdout.txt 2>&1 < /dev/null &) && sleep 5 && pgrep -fc '^bash scripts/run_queue_mw_v2.sh' && nvidia-smi --query-gpu=name --format=csv,noheader; nproc; free -g | sed -n 2p"
echo "mw_v2 started on $IP:$PORT; now: bash \"Step 1/scripts/watch_mw_v2.sh\" $IP $PORT"
