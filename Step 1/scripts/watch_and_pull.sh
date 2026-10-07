#!/usr/bin/env bash
# Runs LOCALLY (always under bash). Watches a box's queue and pulls the results THE MOMENT it finishes, so the box can be
# released at once (OBS 5.43: a silent watcher once left a paid box idle for 30 minutes).
#   bash "Step 1/scripts/watch_and_pull.sh" <ip> <port> <tag> [remote_out=results/<tag>]
# - The FIRST poll is printed; if the box cannot be reached the script stops with an error instead of waiting silently.
# - Polls every 60 s; ends on DONE or ABORTED, after 10 unreachable polls in a row, or after MAX_H hours (default 4).
# - Pulls everything except traces (*.npz), which are large and can be regenerated from the checkpoints, then prints
#   "SAFE TO RELEASE THE BOX".
set -uo pipefail
IP="$1"; PORT="$2"; TAG="$3"; ROUT="${4:-results/$TAG}"; KEY="${KEY:-$HOME/.ssh/vast_ed25519}"; MAX_H="${MAX_H:-4}"
RDIR="${RDIR:-igen_q}"                                    # the remote deploy dir (remote_queue.sh's 6th argument)
HERE="$(cd "$(dirname "$0")/.." && pwd)"; DEST="$HERE/results/${TAG}_remote/$TAG"; mkdir -p "$DEST"
SSHOPT=(-i "$KEY" -o IdentitiesOnly=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -p "$PORT")
status() {
  ssh "${SSHOPT[@]}" "root@$IP" "cd ~/$RDIR/'Step 1' 2>/dev/null || exit 1
    [ -f $ROUT/DONE ] && echo DONE; [ -f $ROUT/ABORTED ] && echo ABORTED
    echo \"jobs done=\$(grep -c '^done ' results/queue.log 2>/dev/null) fail=\$(grep -c '^FAIL ' results/queue.log 2>/dev/null)\"
    tail -1 results/queue.log 2>/dev/null" 2>/dev/null | grep -v "^Welcome\|^Have fun\|^AI agents"
}
first=$(status)
if [ -z "$first" ]; then echo "CANNOT REACH THE BOX ($IP:$PORT) — fix this before trusting the watcher"; exit 2; fi
echo "first poll OK ($(date -u +%H:%M:%S) UTC): $(echo "$first" | tr '\n' ' ')"
t0=$(date +%s); misses=0; last=""; reason=""
while true; do
  s=$(status)
  if [ -z "$s" ]; then
    misses=$((misses + 1)); [ $misses -ge 10 ] && { echo "box unreachable 10 polls in a row — pulling what exists"; reason=unreachable; break; }
    sleep 60; continue
  fi
  misses=0
  if [ "$s" != "$last" ]; then echo "$(date -u +%H:%M) $(echo "$s" | tr '\n' ' ')"; last="$s"; fi
  echo "$s" | grep -q "^DONE" && { echo "QUEUE DONE"; reason=done; break; }
  echo "$s" | grep -q "^ABORTED" && { echo "QUEUE ABORTED — pulling logs for diagnosis"; reason=aborted; break; }
  [ $(( $(date +%s) - t0 )) -gt $(( MAX_H * 3600 )) ] && { echo "time limit reached — pulling what exists"; reason=timelimit; break; }
  sleep 60
done
for i in 1 2 3; do
  rsync -az --partial --exclude '*.npz' -e "ssh ${SSHOPT[*]}" "root@$IP:~/$RDIR/Step\ 1/$ROUT/" "$DEST/" && break
  echo "rsync attempt $i failed, retrying"; sleep 5
done
rsync -az -e "ssh ${SSHOPT[*]}" "root@$IP:~/$RDIR/Step\ 1/results/queue.log" "$HERE/results/${TAG}_remote/" 2>/dev/null || true
rsync -az --include '*/' --include '*.log' --exclude '*' -e "ssh ${SSHOPT[*]}" "root@$IP:/tmp/" "$HERE/results/${TAG}_remote/tmp_logs/" 2>/dev/null || true
echo "PULLED to $DEST: $(find "$DEST" -name '*.json' | wc -l | tr -d ' ') json files; verdict: $([ -f "$DEST/verdict.txt" ] && echo yes || echo NO)"
busy=$(ssh "${SSHOPT[@]}" "root@$IP" "pgrep -fc 'run_[m]ubench|run_m[u].py|run_[q]ueue' || true" 2>/dev/null | grep -v "^Welcome\|^Have fun\|^AI agents" | tail -1)
if { [ "$reason" = done ] || [ "$reason" = aborted ]; } && [ "${busy:-0}" -gt 0 ] 2>/dev/null; then
  echo "THIS QUEUE ($TAG) IS DONE AND PULLED, BUT $busy OTHER JOB PROCESSES ARE STILL RUNNING ON THE BOX — DO NOT RELEASE YET."
elif [ "$reason" = done ] || [ "$reason" = aborted ]; then
  echo "SAFE TO RELEASE THE BOX ($(date -u +%H:%M) UTC). Traces (*.npz) were left on the box on purpose."
else
  echo "NOT FINISHED ($reason) — DO NOT RELEASE THE BOX: only a partial pull. Re-run this watcher (it resumes the pull)."
fi
