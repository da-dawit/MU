#!/usr/bin/env bash
# On the Mac: the code and what run_box_c.sh needs onto a box, then run_box_c.sh (OBS 5.241, 5.242). Write
# ~/.wandb_env on the box first. Uploaded as box4 and box5 staged them: the development lives' P minds and L models
# (lives 0-4 from results/box_mw/mw_learned, 5-9 from results/box_mw/lives10/runs); the ML45 schema minds (rebuilt,
# results/box_next/next/minds) and L45's models; OBS 5.219's designed-clip children and their models (cw5_gut_r).
#   [JOBS= CHAINS= WORKERS= NEED_GB=] bash "Step 1/scripts/launch_box_c.sh" <ip> <port>       then: bash "Step 1/scripts/watch_box_c.sh" <ip> <port>
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
BAD_HOSTS="81.166.173.12"
case " $BAD_HOSTS " in *" $IP "*) [ "${FORCE:-0}" = 1 ] || { echo "refusing $IP: a host that failed before (FORCE=1 overrides)"; exit 1; };; esac
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
R="root@$IP:~/igen_q/Step\ 1"
$SSH root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results/boxc/minds ~/igen_q/'Step 1'/results/boxc/models ~/igen_q/'Step 1'/results/cw5_gut/lives ~/igen_q/'Step 1'/results/cw5_gut/models ~/igen_q/'Step 1'/results/external"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "$R/"
rsync -az -e "$SSH" results/external/causalworld_fig10_bar_values.csv "$R/results/external/"
for s in 0 1 2 3 4; do
  rsync -az -e "$SSH" results/box_mw/mw_learned/minds/P_s$s.pkl "$R/results/boxc/minds/"
  rsync -az -e "$SSH" results/box_mw/mw_learned/models/L_s$s "$R/results/boxc/models/"
  rsync -az -e "$SSH" results/box_next/next/minds/P45_rel_s$s.pkl "$R/results/boxc/minds/"
  rsync -az -e "$SSH" results/box_mw/mw_learned/models/L45_s$s "$R/results/boxc/models/"
  rsync -az -e "$SSH" results/box_cw/cw5_gut_r/lives/P_s$s "$R/results/cw5_gut/lives/"
  rsync -az -e "$SSH" results/box_cw/cw5_gut_r/models/s$s "$R/results/cw5_gut/models/"
done
for s in 5 6 7 8 9; do
  rsync -az -e "$SSH" results/box_mw/lives10/runs/minds/P_s$s.pkl "$R/results/boxc/minds/"
  rsync -az -e "$SSH" results/box_mw/lives10/runs/models/L_s$s "$R/results/boxc/models/"
done
QENV=""; for v in JOBS CHAINS WORKERS NEED_GB; do eval "x=\${$v:-}"; [ -n "$x" ] && QENV="$QENV $v='$x'"; done
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (env $QENV nohup bash scripts/run_box_c.sh > results/boxc_stdout.txt 2>&1 < /dev/null &) && sleep 3 && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo nproc \$(nproc); cat /sys/fs/cgroup/cpu.max 2>/dev/null || cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us; free -g | sed -n 2p; df -BG --output=avail ~ | tail -1"
echo "run_box_c.sh started on $IP:$PORT; now: bash \"Step 1/scripts/watch_box_c.sh\" $IP $PORT"
