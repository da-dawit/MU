#!/usr/bin/env bash
# On the Mac: start box5 (OBS 5.217): the fair comparison on the GPU (run_baselines_fair.sh: install, a smoke run,
# then the runs), ML10 (run_queue_mw_ml10.sh) and the MU tests (run_queue_mw_box5.sh). The two MU queues share one
# limit on tests at once (each counts every test on the box). Write ~/.wandb_env on the box first (never printed).
#   [ONLY=box5] [SCHEMA=0] [JMAX=n] [BTOTAL=22_500_000] [BSEEDS="1 2"] [LIVES5="0 1 2 3 4"] [FORCE=1] bash "Step 1/scripts/launch_box5.sh" <ip> <port>
#   then: bash "Step 1/scripts/watch_box5.sh" <ip> <port>
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
BAD_HOSTS="81.166.173.12"
case " $BAD_HOSTS " in *" $IP "*) [ "${FORCE:-0}" = 1 ] || { echo "refusing $IP: a host that failed before (FORCE=1 overrides)"; exit 1; };; esac
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
CPUS=$($SSH root@"$IP" 'q=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null | cut -d" " -f1); p=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null | cut -d" " -f2)
  [ -z "$q" ] && { q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null); }
  if [ -n "$q" ] && [ "$q" != "max" ] && [ "$q" != "-1" ]; then echo $(( q / p )); else nproc; fi' 2>/dev/null | tail -1)
GPU=$($SSH root@"$IP" "nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1" 2>/dev/null | tail -1)
ONLY=${ONLY:-all}                                       # box5: the MU tests alone (no baselines, no ML10)
[ -n "$GPU" ] || [ "$ONLY" = box5 ] || { echo "no GPU on this box: the fair comparison and ML10's models need one"; exit 1; }
RES=$(( CPUS / 3 )); [ $RES -gt 96 ] && RES=96          # (CPUs left to the baselines' 270 env processes)
[ "$ONLY" = box5 ] && RES=4                             # (alone: nearly every CPU to the tests)
J=$(( (CPUS - RES) / 16 )); [ $J -lt 2 ] && J=2
[ -n "${JMAX:-}" ] && [ $J -gt $JMAX ] && J=$JMAX
BTOTAL=${BTOTAL:-45_000_000}; BSEEDS=${BSEEDS:-1 2 3}; LIVES5=${LIVES5:-0 1 2 3 4 5 6 7 8 9}   # (a small box: fewer)
echo "baselines: $BTOTAL steps, seeds $BSEEDS; box5 lives: $LIVES5"
echo "box: $CPUS CPUs, GPU ${GPU} MiB -> MU tests: up to $J at once (both queues together), $RES CPUs left to the baselines"
ST=$(mktemp -d)/stage; bash scripts/stage_box5.sh "$ST"
$SSH root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results" > /dev/null
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "root@$IP:~/igen_q/Step\ 1/"
rsync -azL -e "$SSH" "$ST/results/box5" "root@$IP:~/igen_q/Step\ 1/results/"
f=results/box_mw/mw_learned/minds/P_s0.pkl
[ "$($SSH root@"$IP" "md5sum ~/igen_q/'Step 1'/results/box5/minds/P_s0.pkl | cut -d' ' -f1")" = "$(md5 -q $f)" ] || { echo "upload failed its checksum"; exit 1; }
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && { [ -x /tmp/mw312/bin/python ] || { command -v uv > /dev/null || pip install -q uv; uv venv -q -p /venv/main/bin/python --system-site-packages /tmp/mw312 && uv pip install -q --python /tmp/mw312/bin/python metaworld==3.1.1 packaging; }; } > results/box5_setup.log 2>&1 && /tmp/mw312/bin/python -c 'import metaworld, mujoco, torch' && { /venv/main/bin/python -c 'import wandb, yaml' 2> /dev/null || uv pip install -q --python /venv/main/bin/python wandb pyyaml; } >> results/box5_setup.log 2>&1" || { echo "setup failed on the box: see results/box5_setup.log there"; exit 1; }   # (once, before the two MU queues)
if [ "$ONLY" = box5 ]; then
  $SSH root@"$IP" "cd ~/igen_q/'Step 1' && (JOBS=$J WORKERS=16 SCHEMA=${SCHEMA:-1} LIVES=\"$LIVES5\" nohup bash scripts/run_queue_mw_box5.sh > results/box5_stdout.txt 2>&1 < /dev/null &) && sleep 8 && pgrep -fc '^bash scripts/run_queue_mw_box5.sh'"
  echo "box5 alone started on $IP:$PORT; now: bash \"Step 1/scripts/watch_box5.sh\" $IP $PORT"; exit 0
fi
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (nohup bash -c 'bash scripts/run_baselines_fair.sh install && bash scripts/run_baselines_fair.sh smoke && grep -q \"smoke: exit 0 exit 0\" results/baselines_fair/queue.log && TOTAL=$BTOTAL SEEDS=\"$BSEEDS\" bash scripts/run_baselines_fair.sh run || echo \"\$(date -u +%H:%M:%S) baselines stopped before the runs (see install.log, smoke_*.log)\" >> results/baselines_fair/queue.log' > results/baselines_fair_stdout.txt 2>&1 < /dev/null &) \
  && (JOBS=$J WORKERS=16 nohup bash scripts/run_queue_mw_ml10.sh > results/ml10_stdout.txt 2>&1 < /dev/null &) \
  && (JOBS=$J WORKERS=16 SCHEMA=${SCHEMA:-1} LIVES=\"$LIVES5\" nohup bash scripts/run_queue_mw_box5.sh > results/box5_stdout.txt 2>&1 < /dev/null &) \
  && sleep 8 && pgrep -fc '^bash scripts/run_queue_mw_box5.sh' && pgrep -fc '^bash scripts/run_queue_mw_ml10.sh'"
echo "box5 started on $IP:$PORT; now: bash \"Step 1/scripts/watch_box5.sh\" $IP $PORT"
