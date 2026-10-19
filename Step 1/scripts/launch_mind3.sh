#!/usr/bin/env bash
# On the Mac: the code, the seven-task object model, the learned hand and the first play of pick-and-place onto a new
# box, then run_queue_cw5_mind3.sh (MU-3 with a body and emotion, ADR-E57). Write ~/.wandb_env on the box first.
#   bash "Step 1/scripts/launch_mind3.sh" <ip> <port>
#   then: bash "Step 1/scripts/watch_cw2.sh" <ip> <port>        (pulls every stage; says when to release the box)
set -eu
IP=$1; PORT=$2; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
BAD_HOSTS="81.166.173.12"            # lost SSH under test load twice (2026-10-11, 2026-10-16): OBS 5.140-5.141
case " $BAD_HOSTS " in *" $IP "*) [ "${FORCE:-0}" = 1 ] || { echo "refusing $IP: a host that failed before (FORCE=1 overrides)"; exit 1; };; esac
O=results/box_cw/cw_objects5
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
$SSH root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results/cw_objects5/play1 ~/igen_q/'Step 1'/results/cw_objects5/play2"
rsync -az --exclude results --exclude figures --exclude wandb --exclude '__pycache__' --exclude '*.pt' --exclude '*.npz' \
      -e "$SSH" ./ "root@$IP:~/igen_q/Step\ 1/"
rsync -az -e "$SSH" "$O"/objworld7.pt "$O"/hand7.pt "root@$IP:~/igen_q/Step\ 1/results/cw_objects5/"
rsync -az -e "$SSH" "$O"/pick_and_place.npz "root@$IP:~/igen_q/Step\ 1/results/cw_objects5/play1/"
[ -f results/box_cw/cw_think5/felt_memory.pkl ] && rsync -az -e "$SSH" results/box_cw/cw_think5/felt_memory.pkl \
      "root@$IP:~/igen_q/Step\ 1/results/cw_think5/" || true      # once pulled, the memory travels as it is
$SSH root@"$IP" "cd ~/igen_q/'Step 1' && (nohup bash scripts/run_queue_cw5_mind3.sh > results/cw_queue5_stdout.txt 2>&1 < /dev/null &) && sleep 5 && pgrep -fc '^bash scripts/run_queue_cw5_mind3.sh' && nvidia-smi --query-gpu=name --format=csv,noheader; nproc; free -g | sed -n 2p"
echo "mind3 started on $IP:$PORT; now: bash \"Step 1/scripts/watch_cw2.sh\" $IP $PORT"
