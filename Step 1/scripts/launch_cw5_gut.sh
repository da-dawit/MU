#!/usr/bin/env bash
# On the Mac: the code and the published agents' values onto a box, then run_queue_cw5_gut.sh (MU-3 with the gut and the
# parent on CausalWorld, five lives). Write ~/.wandb_env on the box first. Nothing of an earlier play or model travels:
# every life makes its own.
#   bash "Step 1/scripts/launch_cw5_gut.sh" <ip> <port>   [env: SEEDS ROUNDS HARD JOBS LIFE_JOBS HEADLINE NEED_GB GRIPS
#        GRIP_PLAY CHILD_GRIP_PLAY PLAY_TASKS HEADLINE_L LIFE_TASKS; NICE: the queue's nice level, as other work
#        on the box has, so neither starves the other]
#   then: bash "Step 1/scripts/watch_cw5_gut.sh" <ip> <port>   (pulls as results land; says when to release the box)
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
BAD_HOSTS="81.166.173.12"            # lost SSH under test load twice (2026-10-11, 2026-10-16): OBS 5.140-5.141
case " $BAD_HOSTS " in *" $IP "*) [ "${FORCE:-0}" = 1 ] || { echo "refusing $IP: a host that failed before (FORCE=1 overrides)"; exit 1; };; esac
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
QENV=""                              # the queue's overrides, as given here
for v in SEEDS ROUNDS HARD JOBS LIFE_JOBS HEADLINE NEED_GB GRIPS GRIP_PLAY CHILD_GRIP_PLAY PLAY_TASKS HEADLINE_L LIFE_TASKS; do
  eval "x=\${$v:-}"; [ -n "$x" ] && QENV="$QENV $v='$x'"
done
$SSH root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results/external"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "root@$IP:~/igen_q/Step\ 1/"
rsync -az -e "$SSH" results/external/causalworld_fig10_bar_values.csv "root@$IP:~/igen_q/Step\ 1/results/external/"
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (env $QENV nohup nice -n ${NICE:-0} bash scripts/run_queue_cw5_gut.sh > results/cw5_gut_stdout.txt 2>&1 < /dev/null &) && sleep 5 && cat results/cw5_gut/queue.pid && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo nproc \$(nproc); cat /sys/fs/cgroup/cpu.max 2>/dev/null; free -g | sed -n 2p"
echo "run_queue_cw5_gut.sh started on $IP:$PORT ($QENV); now: bash \"Step 1/scripts/watch_cw5_gut.sh\" $IP $PORT"
