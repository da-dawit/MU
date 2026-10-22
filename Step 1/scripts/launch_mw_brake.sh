#!/usr/bin/env bash
# On the Mac: the code, MU's learned models, and the seeds battery's jump lives and development results onto a box, then
# run_queue_mw_brake.sh (OBS 5.186). Write ~/.wandb_env on the box first (never printed).
#   bash "Step 1/scripts/launch_mw_brake.sh" <ip> <port>         (JOBS=7 WORKERS=16 by default: builds run alongside)
#   then: bash "Step 1/scripts/watch_mw_brake.sh" <ip> <port>
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
BAD_HOSTS="81.166.173.12"
case " $BAD_HOSTS " in *" $IP "*) [ "${FORCE:-0}" = 1 ] || { echo "refusing $IP: a host that failed before (FORCE=1 overrides)"; exit 1; };; esac
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
$SSH root@"$IP" "nproc; free -g | head -2; mkdir -p ~/igen_q/'Step 1'/results/box_mw/mw_learn ~/igen_q/'Step 1'/results/mw_seeds/minds ~/igen_q/'Step 1'/results/mw_seeds/dev"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "root@$IP:~/igen_q/Step\ 1/"
rsync -az -e "$SSH" results/box_mw/mw_learn/objworld.pt results/box_mw/mw_learn/hand.pt "root@$IP:~/igen_q/Step\ 1/results/box_mw/mw_learn/"
rsync -az -e "$SSH" results/box_mw/mw_seeds/minds/jump_s?.pkl "root@$IP:~/igen_q/Step\ 1/results/mw_seeds/minds/"
rsync -az -e "$SSH" results/box_mw/mw_seeds/dev/base_s?.txt results/box_mw/mw_seeds/dev/jump_s?.txt "root@$IP:~/igen_q/Step\ 1/results/mw_seeds/dev/"
for f in results/box_mw/mw_learn/objworld.pt results/box_mw/mw_learn/hand.pt results/box_mw/mw_seeds/minds/jump_s0.pkl; do
  b=${f#results/box_mw/}; case $b in mw_learn/*) r="results/box_mw/$b";; *) r="results/$b";; esac
  [ "$($SSH root@"$IP" "md5sum ~/igen_q/'Step 1'/$r | cut -d' ' -f1")" = "$(md5 -q $f)" ] || { echo "upload of $f failed its checksum"; exit 1; }
done
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (JOBS=${JOBS:-7} WORKERS=${WORKERS:-16} nohup bash scripts/run_queue_mw_brake.sh > results/mwb_queue_stdout.txt 2>&1 < /dev/null &) && sleep 5 && pgrep -fc '^bash scripts/run_queue_mw_brake.sh'"
echo "mw_brake started on $IP:$PORT; now: bash \"Step 1/scripts/watch_mw_brake.sh\" $IP $PORT"
