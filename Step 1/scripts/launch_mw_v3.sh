#!/usr/bin/env bash
# On the Mac: the code onto a box (everything else is made there: a slow link, 2026-10-21), then
# run_queue_mw_v3.sh (ADR-E69; FINAL=1 also runs ML45's five test tasks, once). Write ~/.wandb_env on the box first
# (never printed).
#   FINAL=1 bash "Step 1/scripts/launch_mw_v3.sh" <ip> <port>
#   then: bash "Step 1/scripts/watch_mw_v3.sh" <ip> <port>      (pulls each stage as it lands; says when to release)
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
BAD_HOSTS="81.166.173.12"            # lost SSH under test load twice (2026-10-11, 2026-10-16): OBS 5.140-5.141
case " $BAD_HOSTS " in *" $IP "*) [ "${FORCE:-0}" = 1 ] || { echo "refusing $IP: a host that failed before (FORCE=1 overrides)"; exit 1; };; esac
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
$SSH root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results/mw_v3/data ~/igen_q/'Step 1'/results/mw_v3/dev_models"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "root@$IP:~/igen_q/Step\ 1/"
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (FINAL=${FINAL:-0} nohup bash scripts/run_queue_mw_v3.sh > results/mw3_queue_stdout.txt 2>&1 < /dev/null &) && sleep 5 && pgrep -fc '^bash scripts/run_queue_mw_v3.sh'"
echo "mw_v3 started on $IP:$PORT (FINAL=${FINAL:-0}); now: bash \"Step 1/scripts/watch_mw_v3.sh\" $IP $PORT"
