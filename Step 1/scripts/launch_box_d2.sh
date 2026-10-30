#!/usr/bin/env bash
# On the Mac, while run_box_d.sh runs: the code, and the development tests gate R is paired with (P's, P_nudge's and
# PL's: report_box_d.py's paths), onto the box; then run_box_d2.sh (OBS 5.244's addendum).
#   [CHAINS=] bash "Step 1/scripts/launch_box_d2.sh" <ip> <port>     then: bash "Step 1/scripts/watch_box_d.sh" <ip> <port>
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
BAD_HOSTS="81.166.173.12"
case " $BAD_HOSTS " in *" $IP "*) [ "${FORCE:-0}" = 1 ] || { echo "refusing $IP: a host that failed before (FORCE=1 overrides)"; exit 1; };; esac
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
R="root@$IP:~/igen_q/Step\ 1"
$SSH root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results/box_cw/cw5_gut_r/tests ~/igen_q/'Step 1'/results/box_next/cw5_nudge/tests ~/igen_q/'Step 1'/results/box_cw/cw5_gut2/tests"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "$R/"
rsync -az -e "$SSH" --include 'think_*_P_s[0-9].json' --exclude '*' results/box_cw/cw5_gut_r/tests/ "$R/results/box_cw/cw5_gut_r/tests/"
rsync -az -e "$SSH" --include 'think_*_PN_s[0-9].json' --exclude '*' results/box_next/cw5_nudge/tests/ "$R/results/box_next/cw5_nudge/tests/"
rsync -az -e "$SSH" --include 'think_*_PL_s[0-9].json' --exclude '*' results/box_cw/cw5_gut2/tests/ "$R/results/box_cw/cw5_gut2/tests/"
QENV=""; [ -n "${CHAINS:-}" ] && QENV="CHAINS=$CHAINS"
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (env $QENV nohup bash scripts/run_box_d2.sh > results/boxd2_stdout.txt 2>&1 < /dev/null &) && sleep 2 && cat results/boxd2/logs/queue.log && ls results/box_cw/cw5_gut_r/tests results/box_next/cw5_nudge/tests results/box_cw/cw5_gut2/tests | wc -l"
echo "run_box_d2.sh started on $IP:$PORT"
