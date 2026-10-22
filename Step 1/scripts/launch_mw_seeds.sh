#!/usr/bin/env bash
# On the Mac: the code and MU's learned models (results/box_mw/mw_learn: objworld.pt, hand.pt) onto a box, then
# run_queue_mw_seeds.sh (OBS 5.183, ADR-E72). Write ~/.wandb_env on the box first (never printed).
#   bash "Step 1/scripts/launch_mw_seeds.sh" <ip> <port>        (JOBS=12 on a 192-thread box; default 8 x 16 workers)
#   then: bash "Step 1/scripts/watch_mw_seeds.sh" <ip> <port>    (pulls each stage as it lands; says when to release)
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
BAD_HOSTS="81.166.173.12"            # lost SSH under test load twice (2026-10-11, 2026-10-16): OBS 5.140-5.141
case " $BAD_HOSTS " in *" $IP "*) [ "${FORCE:-0}" = 1 ] || { echo "refusing $IP: a host that failed before (FORCE=1 overrides)"; exit 1; };; esac
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
$SSH root@"$IP" "nproc; free -g | head -2; mkdir -p ~/igen_q/'Step 1'/results/box_mw/mw_learn"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "root@$IP:~/igen_q/Step\ 1/"
for f in objworld.pt hand.pt; do                                     # small, but the link may be slow: check them
  rsync -az -e "$SSH" results/box_mw/mw_learn/$f "root@$IP:~/igen_q/Step\ 1/results/box_mw/mw_learn/"
  [ "$($SSH root@"$IP" "md5sum ~/igen_q/'Step 1'/results/box_mw/mw_learn/$f | cut -d' ' -f1")" = "$(md5 -q results/box_mw/mw_learn/$f)" ] \
    || { echo "upload of $f failed its checksum"; exit 1; }
done
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (JOBS=${JOBS:-8} WORKERS=${WORKERS:-16} nohup bash scripts/run_queue_mw_seeds.sh > results/mws_queue_stdout.txt 2>&1 < /dev/null &) && sleep 5 && pgrep -fc '^bash scripts/run_queue_mw_seeds.sh'"
echo "mw_seeds started on $IP:$PORT; now: bash \"Step 1/scripts/watch_mw_seeds.sh\" $IP $PORT"
