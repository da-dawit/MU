#!/usr/bin/env bash
# On the Mac: the code and what run_next_box.sh needs onto a box, then run_next_box.sh. Write ~/.wandb_env on the box
# first. Uploaded: OBS 5.219's designed-clip children and their models (from the resumed run, results/box_cw/cw5_gut_r),
# each ML45 life's P45 mind (results/box_mw/ml45_honest/minds) and its models (results/box_mw/mw_learned/models/L45_s*).
#   bash "Step 1/scripts/launch_next_box.sh" <ip> <port>     (FORCE=1 for a host that failed before)
#   then: bash "Step 1/scripts/watch_next_box.sh" <ip> <port>
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
BAD_HOSTS="81.166.173.12"
case " $BAD_HOSTS " in *" $IP "*) [ "${FORCE:-0}" = 1 ] || { echo "refusing $IP: a host that failed before (FORCE=1 overrides)"; exit 1; };; esac
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
R="root@$IP:~/igen_q/Step\ 1"
$SSH root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results/cw5_gut/lives ~/igen_q/'Step 1'/results/cw5_gut/models ~/igen_q/'Step 1'/results/cw5_gut2/lives ~/igen_q/'Step 1'/results/cw5_gut2/models ~/igen_q/'Step 1'/results/next/minds ~/igen_q/'Step 1'/results/next/models ~/igen_q/'Step 1'/results/external"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "$R/"
rsync -az -e "$SSH" results/external/causalworld_fig10_bar_values.csv "$R/results/external/"
for s in 0 1 2 3 4; do
  rsync -az -e "$SSH" results/box_cw/cw5_gut_r/lives/P_s$s "$R/results/cw5_gut/lives/"
  rsync -az -e "$SSH" results/box_cw/cw5_gut_r/models/s$s "$R/results/cw5_gut/models/"
  rsync -az -e "$SSH" results/box_cw/cw5_gut2/lives/PL_s$s "$R/results/cw5_gut2/lives/"
  rsync -az -e "$SSH" results/box_cw/cw5_gut_r/models/s$s "$R/results/cw5_gut2/models/"
  rsync -az -e "$SSH" results/box_mw/ml45_honest/minds/P45_s$s.pkl "$R/results/next/minds/"
  rsync -az -e "$SSH" results/box_mw/mw_learned/models/L45_s$s "$R/results/next/models/"
done
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (nohup bash scripts/run_next_box.sh > results/next_stdout.txt 2>&1 < /dev/null &) && sleep 3 && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo nproc \$(nproc); cat /sys/fs/cgroup/cpu.max 2>/dev/null; free -g | sed -n 2p; df -BG --output=avail ~ | tail -1"
echo "run_next_box.sh started on $IP:$PORT; now: bash \"Step 1/scripts/watch_next_box.sh\" $IP $PORT"
