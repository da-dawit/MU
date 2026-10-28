#!/usr/bin/env bash
# On the Mac: finish run_queue_cw5_gut.sh (OBS 5.219) on a NEW box from what was pulled from boxes that stopped.
# results/box_cw/cw5_gut_a (seeds 0-2) and cw5_gut_b (seeds 3-4) are merged into one results/cw5_gut, uploaded, and the
# queue started for all five seeds: every job that finished (its .ok mark) is skipped. Not uploaded:
# - lives that never finished (no .ok): they are redone from the start;
# - the .ok marks of plays such a life reads: the raw plays never left the old boxes (by design), so those plays are
#   redone, from the same seeds (collect_objects5 --seed, --world_seed0).
#   bash "Step 1/scripts/stage_cw5_resume.sh" <ip> <port>     (write ~/.wandb_env on the box first; env: SEEDS JOBS
#        LIFE_JOBS GRIPS LIFE_TASKS NICE FORCE, passed to launch_cw5_gut.sh; DRY=1 stages without uploading)
#   then: DST=results/box_cw/cw5_gut_r bash "Step 1/scripts/watch_cw5_gut.sh" <ip> <port>
set -eu
IP=${1:-}; PORT=${2:-}; KEY="$HOME/.ssh/vast_ed25519"
cd "$(dirname "$0")/.."
ST=${STAGE:-$(mktemp -d)}/cw5_gut; rm -rf "$ST"; mkdir -p "$ST/logs"
for d in results/box_cw/cw5_gut_a results/box_cw/cw5_gut_b; do       # (their seeds differ; smoke.ok is in both)
  rsync -a --exclude 'logs/wb_stream.txt' --exclude 'logs/queue.log' "$d/" "$ST/"
  cp "$d/logs/queue.log" "$ST/logs/queue_$(basename "$d").log"     # (each old box's history kept beside the new log)
done
cat results/box_cw/cw5_gut_a/jobs.txt results/box_cw/cw5_gut_b/jobs.txt > "$ST/jobs_old.txt"
for L in "$ST"/lives/*/; do
  n=$(basename "$L")
  [ -f "$ST/marks/life_$n.ok" ] && continue
  echo "redo life $n (it never finished)"; rm -rf "$L"
  for p in $(grep "^life_$n|" "$ST/jobs_old.txt" | grep -o -- "--plays results/cw5_gut/play/[A-Z]*_s[0-9]*" | sed 's#.*/##'); do
    [ -f "$ST/marks/play_$p.ok" ] && { echo "  redo play $p (life $n reads it)"; rm -f "$ST/marks/play_$p.ok"; }
  done
done
echo "staged in $ST: $(ls "$ST/marks" | grep -c '\.ok$') jobs done, $(ls "$ST/lives" | wc -l | tr -d ' ') lives, $(ls "$ST/tests" | wc -l | tr -d ' ') test files"
[ "${DRY:-0}" = 1 ] && exit 0
[ -n "$IP" ] && [ -n "$PORT" ] || { echo "usage: stage_cw5_resume.sh <ip> <port>"; exit 1; }
SSH="ssh -p $PORT -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=10"
$SSH root@"$IP" "mkdir -p ~/igen_q/'Step 1'/results/cw5_gut && test ! -f ~/igen_q/'Step 1'/results/cw5_gut/queue.pid" \
  || { echo "the box has a cw5_gut queue already: not overwriting it"; exit 1; }
rsync -az -e "$SSH" "$ST/" "root@$IP:~/igen_q/Step\ 1/results/cw5_gut/"
SEEDS=${SEEDS:-"0 1 2 3 4"} GRIPS=${GRIPS:-"designed learned"} LIFE_TASKS=${LIFE_TASKS:-pushing,picking} \
  bash scripts/launch_cw5_gut.sh "$IP" "$PORT"
