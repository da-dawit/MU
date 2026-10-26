#!/usr/bin/env bash
# On the Mac: stage what run_queue_mw_box4.sh needs (stage_box4.sh), upload it with the code, size the run to the box's
# real CPU quota, and start the queue (OBS 5.213). Write ~/.wandb_env on the box first (never printed).
#   bash "Step 1/scripts/launch_mw_box4.sh" <ip> <port>
#   then: bash "Step 1/scripts/watch_mw_box4.sh" <ip> <port>
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
BAD_HOSTS="81.166.173.12"
case " $BAD_HOSTS " in *" $IP "*) [ "${FORCE:-0}" = 1 ] || { echo "refusing $IP: a host that failed before (FORCE=1 overrides)"; exit 1; };; esac
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
CPUS=$($SSH root@"$IP" 'q=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null | cut -d" " -f1); p=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null | cut -d" " -f2)
  [ -z "$q" ] && { q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null); }
  if [ -n "$q" ] && [ "$q" != "max" ] && [ "$q" != "-1" ]; then echo $(( q / p )); else nproc; fi' 2>/dev/null | tail -1)
MEM=$($SSH root@"$IP" "free -g | awk '/^Mem:/ {print \$2}'" 2>/dev/null | tail -1)
J=$(( CPUS / 16 )); JM=$(( (MEM - 60) / 30 ))       # (each run of 16 workers ~25-30 GB, builds and the rest ~60 GB:
[ $JM -lt $J ] && J=$JM; [ $J -lt 3 ] && J=3          #  the box of 2026-10-26 likely ran out of memory)
echo "box: $CPUS CPUs usable, $MEM GB -> $J runs at once, 16 workers each"
ST=$(mktemp -d)/stage; bash scripts/stage_box4.sh "$ST"
$SSH root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results" > /dev/null
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "root@$IP:~/igen_q/Step\ 1/"
rsync -azL -e "$SSH" "$ST/results/box4" "root@$IP:~/igen_q/Step\ 1/results/"
f=results/box_mw/mw_learned/minds/P_s0.pkl
[ "$($SSH root@"$IP" "md5sum ~/igen_q/'Step 1'/results/box4/minds/P_s0.pkl | cut -d' ' -f1")" = "$(md5 -q $f)" ] || { echo "upload failed its checksum"; exit 1; }
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (JOBS=$J WORKERS=16 nohup bash scripts/run_queue_mw_box4.sh > results/box4_stdout.txt 2>&1 < /dev/null &) && sleep 5 && pgrep -fc '^bash scripts/run_queue_mw_box4.sh'"
echo "box4 started on $IP:$PORT; now: bash \"Step 1/scripts/watch_mw_box4.sh\" $IP $PORT"
