#!/usr/bin/env bash
# On the Mac: pull CausalWorld results from a box after every finished stage (OBS 5.95), then say when it is safe to
# release the box. Pulls small files only (json, txt, log, png, gif, the models), never the experience archives.
#   bash "Step 1/scripts/watch_cw2.sh" <ip> <port> [final stage, default ALL; e.g. LIVE after run_live_cw.sh]
set -u
IP=$1; PORT=$2; FINAL=${3:-ALL}; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
DEST=results/box_cw; mkdir -p "$DEST"
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10 -o ServerAliveCountMax=3"
pull() {
  rsync -az -e "$SSH" --include='*/' --include='*.json' --include='*.txt' --include='*.log' --include='*.png' \
        --include='*.gif' --include='model.pt' --include='mind4.pt' --include='memory_caregiver.pkl' \
        --include='lives.npz' --include='mind3.pt' --include='felt_memory.pkl' --include='*.done' --exclude='*' \
        "root@$IP:~/igen_q/Step\ 1/results/" "$DEST/" 2>/dev/null
}
seen=""; fails=0; n=0
while true; do
  st=$($SSH root@"$IP" "ls ~/igen_q/'Step 1'/results/" 2>/dev/null | grep -o 'cw_stage_[A-Za-z0-9_]*\.done' | sort | tr '\n' ' ')
  if [ -z "$st" ]; then                    # unreachable, or no stage finished yet (setup takes a few minutes)
    fails=$((fails + 1)); [ $fails -ge 30 ] && { echo "$(date +%H:%M:%S) no stage marker for 30 polls: check the box"; exit 1; }
  else
    fails=0; n=$((n + 1))
    if [ "$st" != "$seen" ]; then pull; echo "$(date +%H:%M:%S) stages done: $st -> pulled to $DEST"; seen=$st; n=0
    elif [ $((n % 3)) -eq 0 ]; then pull; fi     # every 3 minutes too: per-protocol results leave the box as they come
    case "$st" in *cw_stage_${FINAL}.done*) pull; echo "$(date +%H:%M:%S) $FINAL DONE, results pulled: SAFE TO RELEASE"; exit 0;; esac
  fi
  sleep 60
done
