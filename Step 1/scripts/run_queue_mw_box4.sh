#!/usr/bin/env bash
# The next box run (OBS 5.213, pre-registered): the circular reaction first. Every test evaluates both ways from the
# same adaptation (MU_EVAL_BOTH): NAME with the repeat (MU_REPEAT: the adaptation episode that felt best is done again
# first, mw_repeat) and NAME_own, MU's own way as before. On a box, from "Step 1"; launch_mw_box4.sh uploads the minds,
# models and earlier results into results/box4/{minds,models,prior}. Every test: honest training, learned motor skills,
# structure felt while acting. In order of priority (the pool starts jobs in this order, each once its marker exists):
#   T   traces (cheap, first): every step of 49 goals the whole never met success in or lost (lives 0, 1)
#   R   PJR, lives 0-9: the whole (parent-taught, learned motor skills, the gut, insight, the jump)
#   gR  PJR above PJR_own (paired, pooled 95% CI above zero): the repeat is MU's evaluation from now on
#   gC  PJR_own (the whole as before, = PJ_act) non-inferior to the old pipeline (base) at -0.03 (box3's gate C1)
#   X   if gC, ML45's test tasks (lives 0-4): PJ45R (P45 minds, L45 models, the jump), PJ45R_gut, PJ45R_noins, SJ45R
#       (S45 minds), H45R (the honest minds with designed motor skills, their own models). Declared now: ML45's
#       headline is PJ45R if gR holds, else PJ45R_own.
#   A   lives 0-9: PJR_gut (gut lesioned), PJR_noins (insight off), SJR (the child alone, with the jump), PR (no jump),
#       PJR_noan (story recall's structure mapping lesioned: what isomorphic thinking buys)
#   B   generations: G3 (taught by G2 = P, seeds 5000+/6000+) then G4 (taught by G3, 7000+/8000+) built; tested G1R
#       (= L, no jump), G3R, G4R, G3JR (G3 with the jump), through the lineage's models (L's)
#   Every test whose result was pulled before (results/box4/prior) is not run again.
# Memory: a test starts only with NEED_GB free (default 34), RAMP s apart; at most BUILD_JOBS builds (default 5).
# Restart: tests finished or running are skipped, JOBS counts every test running on the box; NO_BUILDS=1 leaves an
# earlier queue's builds to finish.
# Overrides (rehearsal): LIVES, LIVES45, GOALS, WORKERS, JOBS, DEV_TASKS, BUILD_TASKS, FINAL_TASKS, PE, NO_WB, PY, MW,
# FORCE_GC.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2   # (fewer malloc arenas: less memory)
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}
LIVES=${LIVES:-"0 1 2 3 4 5 6 7 8 9"}; LIVES45=${LIVES45:-"0 1 2 3 4"}
GOALS=${GOALS:-20}; W=${WORKERS:-16}
J=${JOBS:-6}; PE=${PE:-10}
R=results; B4=$R/box4; M=$B4/minds; MO=$B4/models; P0=$B4/prior; D=$B4/dev; X=$B4/ml45; L=$B4/logs
mkdir -p $M $MO $P0 $D $X $L
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/box4_queue.log; }
mark() { touch "$R/box4_stage_$1.done"; log "stage $1 done"; }
PIDS=()
alive() {   # tests running on this box: this queue's and any an earlier queue left running (a restart)
  pgrep -fa "scripts/dev_eval_mw.py|scripts/trace_mw_goals.py" | grep -v -- "--build-only" | grep -v "bash -c" | grep -vc pgrep
}
NEED=${NEED_GB:-34}; RAMP=${RAMP:-60}   # a test of 16 workers starts only with this much memory free (GB); after a
                                        # start, the next waits until the new one has grown (s): the box of
                                        # 2026-10-26 most likely ran out of memory
mem_free() {   # GB this box may still use: its cgroup's limit less what it uses (the page cache left out), else
  local max="" cur="" ina="" avail c      # MemAvailable (a container's /proc/meminfo shows the host's)
  if [ -f /sys/fs/cgroup/memory.max ]; then
    max=$(cat /sys/fs/cgroup/memory.max); cur=$(cat /sys/fs/cgroup/memory.current)
    ina=$(awk '/^inactive_file / {print $2}' /sys/fs/cgroup/memory.stat 2>/dev/null)
  elif [ -f /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then
    max=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes); cur=$(cat /sys/fs/cgroup/memory/memory.usage_in_bytes)
    ina=$(awk '/^total_inactive_file / {print $2}' /sys/fs/cgroup/memory/memory.stat 2>/dev/null)
  fi
  avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo 2>/dev/null); [ -z "$avail" ] && avail=100000
  if [ -n "$max" ] && [ "$max" != max ] && [ "$max" -lt 1000000000000000 ]; then
    c=$(( (max - cur + ${ina:-0}) / 1073741824 )); [ $c -lt $avail ] && avail=$c
  fi
  echo $avail
}
pool() {    # run the commands of file $1, at most $J at once, each once its marker exists and memory allows
  local left next line mark_ cmd started waited=0 free_
  left=$(cat "$1")
  while [ -n "$left" ]; do
    next=""; started=0; n_alive=$(alive)
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      mark_=${line%%|*}; cmd=${line#*|}
      if [ -f "${mark_%.ok}.failed" ]; then log "skipped (its mind or gate failed): ${cmd:0:80}"; continue; fi
      if [ $started = 0 ] && [ -f "$mark_" ] && [ "$n_alive" -lt "$J" ]; then
        free_=$(mem_free)
        if [ "$free_" -ge "$NEED" ] || [ "$n_alive" = 0 ]; then
          bash -c "$cmd" & PIDS+=($!); started=1; waited=0
          log "started: $(echo "$cmd" | grep -o -- '--out [^ ]*' | head -1 | sed 's#.*/##') (memory free ${free_} GB; $((n_alive + 1)) running)"
          continue
        fi
        waited=$((waited + 1)); [ $((waited % 60)) = 1 ] && log "waiting for memory: ${free_} GB free, $n_alive running"
      fi
      next="$next$line"$'\n'
    done <<< "$left"
    left=$(printf "%s" "$next" | sed '/^$/d')
    [ -n "$left" ] && { if [ $started = 1 ]; then sleep $RAMP; else sleep 10; fi; }
  done
  local p; for p in "${PIDS[@]:-}"; do [ -n "$p" ] && wait "$p" 2>/dev/null; done; PIDS=()
}
if [ ! -x "$MW" ]; then
  { command -v uv >/dev/null || pip install -q uv
    uv venv -q -p $PY --system-site-packages /tmp/mw312
    uv pip install -q --python $MW metaworld==3.1.1 packaging; } >> $R/box4_setup.log 2>&1
fi
$MW -c "import metaworld, mujoco, torch" >> $R/box4_setup.log 2>&1 || { log "setup FAILED"; mark MW; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/box4_setup.log 2>&1
[ "${NO_WB:-0}" = 1 ] || pgrep -f "wb_stream.py --name box4" > /dev/null || ( $PY scripts/wb_stream.py --name box4 --until $R/box4_stage_MW.done $B4 $R/box4_queue.log > $R/wb_stream_box4.txt 2>&1 & )
for f in $M/*.pkl; do [ -f "$f" ] && ! pgrep -f -- "--mind $f" > /dev/null && touch "${f%.pkl}.ok"; done   # ready (not in the making)
START_LINE=$(wc -l < $R/box4_queue.log 2>/dev/null || echo 0)   # (failures logged before this queue began do not count)
mark setup
DT=${DEV_TASKS:+--tasks $DEV_TASKS}; BT=${BUILD_TASKS:+--train-tasks $BUILD_TASKS}
ACT="MU_HONEST=1 MU_STRUCTURE=act MU_MOTOR=learned MU_REPEAT=1 MU_EVAL_BOTH=1"
scarce() {  # name parent playseed practiceseed train: a scarce child taught by a parent (OBS 5.192's recipe)
  env MU_HONEST=1 MU_MOTOR=learned MU_POKE_INNATE=0 MU_PLAY_TRIALS=1 MU_LIFT_TRIES=2 MU_POKE_REPEATS=0 \
    MU_PLAY_SEED=$3 MU_PRACTICE_SEED=$4 MU_PRACTICE_EPISODES=$PE MU_PARENT=$M/$2.pkl \
    $MW scripts/dev_eval_mw.py --train $5 $BT --build-only --mind $M/$1.pkl --out $L/build_$1.txt > $L/build_$1.log 2>&1 \
    && touch $M/$1.ok || { log "build $1 FAILED"; touch $M/$1.failed; }
}

# ---- B's builds start at once (single processes, at most BUILD_JOBS lives at a time), G4 after its G3
chain() {
  local s=$1
  if [ -f $M/P_s$s.ok ]; then [ -f $M/G3_s$s.ok ] || scarce G3_s$s P_s$s $((5000 + 100 * s)) $((6000 + 100 * s)) dev; else touch $M/G3_s$s.failed; fi
  if [ -f $M/G3_s$s.ok ]; then [ -f $M/G4_s$s.ok ] || scarce G4_s$s G3_s$s $((7000 + 100 * s)) $((8000 + 100 * s)) dev; else touch $M/G4_s$s.failed; fi
}
[ "${NO_BUILDS:-0}" = 1 ] || ( for s in $LIVES; do        # (NO_BUILDS=1: an earlier queue's builds go on)
    while [ "$(jobs -rp | wc -l)" -ge "${BUILD_JOBS:-5}" ]; do sleep 30; done
    chain $s &
  done; wait ) &
log "builds: G3, G4 for lives $LIVES"

# ---- the tests, in order of priority
JF=$B4/jobs.txt; : > $JF
done_before() {   # out dir: finished before (pulled from an earlier run, or here before a restart, both ways), or
  local own=${1%_s*}_own_s${1##*_s}   # running now (a restart): not run again
  if [ -f $P0/$1.txt ] && [ -f $P0/$own.txt ]; then cp $P0/$1.txt $P0/$own.txt $2/; log "pulled before: $1"; return 0; fi
  grep -q "^== " $2/$1.txt 2>/dev/null && grep -q "^== " $2/$own.txt 2>/dev/null && return 0
  pgrep -f -- "--out $2/$1.txt" > /dev/null && { log "running already: $1"; return 0; }
  return 1
}
dev() {   # out mind models envs...: the development split, both ways (out, and out's _own twin)
  local out=$1 mind=$2 mo=$3; shift 3
  done_before $out $D && return
  local own=${out%_s*}_own_s${out##*_s}
  echo "$M/$mind.ok|env $ACT $* $MW scripts/dev_eval_mw.py $DT --goals $GOALS --workers $W --mind $M/$mind.pkl --models $MO/$mo --out $D/$out.txt --out-own $D/$own.txt > $L/dev_$out.log 2>&1 || echo \$(date -u +%H:%M:%S) dev $out FAILED >> $R/box4_queue.log" >> $JF
}
T=${FINAL_TASKS:-$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML45_V3['test']))")}
fin() {   # out mind models envs...: ML45's test tasks, 10 goals each, both ways; only once gate gC holds
  local out=$1 mind=$2 mo=$3; shift 3
  done_before $out $X && return
  local own=${out%_s*}_own_s${out##*_s}
  echo "$B4/gate_C.ok|[ -f $M/$mind.ok ] && env $ACT $* $MW scripts/dev_eval_mw.py --tasks $T --goals 10 --workers $W --mind $M/$mind.pkl --models $MO/$mo --out $X/$out.txt --out-own $X/$own.txt > $L/ml45_$out.log 2>&1 || echo \$(date -u +%H:%M:%S) ml45 $out FAILED >> $R/box4_queue.log" >> $JF
}
trace_job() {   # life goals...: every step of goals the whole never met success in (PJ_act; OBS 5.213), first
  local s=$1; shift
  [ -f $B4/trace/L$s/done ] && return
  echo "$M/P_s$s.ok|mkdir -p $B4/trace/L$s && env $ACT MU_JUMP=1 $MW scripts/trace_mw_goals.py --mind $M/P_s$s.pkl --models $MO/L_s$s --goals $* --out $B4/trace/L$s --workers $W > $L/trace_L$s.log 2>&1 && touch $B4/trace/L$s/done || echo \$(date -u +%H:%M:%S) trace L$s FAILED >> $R/box4_queue.log" >> $JF
}
trace_job 0 assembly-v3:0,1,2,4,5,7 pick-place-wall-v3:2,4,6,13,15,18 stick-push-v3:0,1,2,3,4,9 hammer-v3:1,3 handle-pull-side-v3:0,1,2,5,12,14
trace_job 1 assembly-v3:0,1,2,3,4,5 pick-place-wall-v3:0,1,2,3,5,7 stick-push-v3:0,1,3,6,8,10 hammer-v3:0,3 handle-pull-side-v3:0,4,8
for s in $LIVES; do dev PJR_s$s P_s$s L_s$s MU_JUMP=1; done                               # R
for s in $LIVES45; do                                                                      # X (after the gate)
  fin PJ45R_s$s P45_s$s L45_s$s MU_JUMP=1
  fin H45R_s$s H45_s$s H45_s$s MU_MOTOR=designed
done
for s in $LIVES45; do
  fin PJ45R_gut_s$s P45_s$s L45_s$s MU_JUMP=1 MU_LESION=gut
  fin PJ45R_noins_s$s P45_s$s L45_s$s MU_JUMP=1 MU_INSIGHT=0
  fin SJ45R_s$s S45_s$s L45_s$s MU_JUMP=1
done
for s in $LIVES; do                                                                        # A
  dev PJR_gut_s$s P_s$s L_s$s MU_JUMP=1 MU_LESION=gut
  dev PJR_noins_s$s P_s$s L_s$s MU_JUMP=1 MU_INSIGHT=0
  dev SJR_s$s S_s$s L_s$s MU_JUMP=1
  dev PR_s$s P_s$s L_s$s
done
for s in $LIVES; do dev PJR_noan_s$s P_s$s L_s$s MU_JUMP=1 MU_LESION=analogy; done
for s in $LIVES; do                                                                        # B
  dev G1R_s$s L_s$s L_s$s
  dev G3R_s$s G3_s$s L_s$s
  dev G4R_s$s G4_s$s L_s$s
  dev G3JR_s$s G3_s$s L_s$s MU_JUMP=1
done

# ---- the gates (fixed in advance), as soon as R is in
( n_all=$(echo $LIVES | wc -w)
  while :; do
    n=0
    for s in $LIVES; do
      { [ -f $D/PJR_s$s.txt ] && grep -q "^== " $D/PJR_s$s.txt; } || tail -n +$((START_LINE + 1)) $R/box4_queue.log | grep -q "dev PJR_s$s FAILED" && n=$((n + 1))
    done
    [ $n -ge $n_all ] && break; sleep 30
  done
  $MW scripts/seeds_gate_mw.py --a "$D/PJR_own_s*.txt" --b "$D/PJR_s*.txt" --gate > $B4/gate_R.txt 2>&1 && touch $B4/gate_R.ok
  $MW scripts/seeds_gate_mw.py --a "$P0/base_s*.txt" --b "$D/PJR_own_s*.txt" --gate --margin 0.03 > $B4/gate_C.txt 2>&1 && touch $B4/gate_C.ok
  [ "${FORCE_GC:-0}" = 1 ] && touch $B4/gate_C.ok                                         # (rehearsal only)
  [ -f $B4/gate_C.ok ] || touch $B4/gate_C.failed
  log "gate R (PJR above PJR_own): $([ -f $B4/gate_R.ok ] && echo 1 || echo 0) ($(tail -1 $B4/gate_R.txt))"
  log "gate C (PJR_own vs base, -0.03): $([ -f $B4/gate_C.ok ] && echo 1 || echo 0) ($(tail -1 $B4/gate_C.txt))"
  log "R: $($MW scripts/arms_report_mw.py $D "PJR:PJR_own" "PJR_own:PJ_act=$P0/PJ_act" | head -2 | tr '\n' ' ')"
  touch $R/box4_stage_gate.done ) &
pool $JF
wait
mark tests

# ---- the reports (all pre-registered comparisons; each arm both ways)
rep() { $MW scripts/seeds_gate_mw.py --a "$1/$2_s*.txt" --b "$1/$3_s*.txt" > $B4/$4.txt 2>&1; }
for w in "" _own; do
  rep $D PJR_gut$w PJR$w what_the_gut_buys$w; rep $D PJR_noins$w PJR$w what_insight_buys$w
  rep $D PR$w PJR$w what_the_jump_buys$w; rep $D SJR$w PJR$w what_the_parent_buys$w
  rep $D PJR_noan$w PJR$w what_isomorphic_thinking_buys$w
  rep $D G1R$w PJR$w G2J_vs_G1$w; rep $D G1R$w PR$w G2_vs_G1$w; rep $D PR$w G3R$w G3_vs_G2$w
  rep $D G3R$w G4R$w G4_vs_G3$w; rep $D G1R$w G4R$w G4_vs_G1$w; rep $D PJR$w G3JR$w whole_G3_vs_G2$w
  rep $X PJ45R_gut$w PJ45R$w ml45_what_the_gut_buys$w; rep $X PJ45R_noins$w PJ45R$w ml45_what_insight_buys$w
  rep $X SJ45R$w PJ45R$w ml45_what_the_parent_buys$w; rep $X H45R$w PJ45R$w ml45_learned_vs_designed$w
done
rep $X PJ45R_own PJ45R ml45_what_the_repeat_buys; rep $X H45R_own H45R ml45_what_the_repeat_buys_designed
mark MW
