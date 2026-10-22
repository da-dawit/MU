#!/usr/bin/env bash
# On the Mac: the code and the seeds battery's base results onto a box, then run_queue_mw_learned.sh (OBS 5.190). Each
# life trains its own models there, so none are uploaded. Write ~/.wandb_env on the box first (never printed).
#   bash "Step 1/scripts/launch_mw_learned.sh" <ip> <port>       (JOBS=14 WORKERS=16 by default; EXTRA="MU_..." for all arms)
#   then: bash "Step 1/scripts/watch_mw_learned.sh" <ip> <port>
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
BAD_HOSTS="81.166.173.12"
case " $BAD_HOSTS " in *" $IP "*) [ "${FORCE:-0}" = 1 ] || { echo "refusing $IP: a host that failed before (FORCE=1 overrides)"; exit 1; };; esac
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
$SSH root@"$IP" "nproc; mkdir -p ~/igen_q/'Step 1'/results/mw_seeds/dev"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "root@$IP:~/igen_q/Step\ 1/"
rsync -az -e "$SSH" results/box_mw/mw_seeds/dev/base_s?.txt "root@$IP:~/igen_q/Step\ 1/results/mw_seeds/dev/"
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (JOBS=${JOBS:-14} WORKERS=${WORKERS:-16} EXTRA='${EXTRA:-}' nohup bash scripts/run_queue_mw_learned.sh > results/mwl_queue_stdout.txt 2>&1 < /dev/null &) && sleep 5 && pgrep -fc '^bash scripts/run_queue_mw_learned.sh'"
echo "mw_learned started on $IP:$PORT; now: bash \"Step 1/scripts/watch_mw_learned.sh\" $IP $PORT"
