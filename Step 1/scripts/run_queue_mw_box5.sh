#!/usr/bin/env bash
# Box5 (OBS 5.217, pre-registered): what the repeat cannot show. Every test evaluates both ways from one adaptation
# (MU_EVAL_BOTH: NAME with the repeat, NAME_own as before). On a box, from "Step 1"; launch_box5.sh uploads the minds,
# models and box4's results into results/box5/{minds,models,prior}. Every test: honest training, learned motor skills,
# structure felt while acting, the repeat. In order of priority:
#   I  insight where the world starts differently (MU_PERTURB=0.05: each free thing slid 5 cm before every evaluation
#      episode, the goal kept): PJRP (the whole), PJRP_noins (insight off), lives 0-9; ML45 PJ45RP, PJ45RP_noins,
#      lives 0-4 (declared measurement)
#   T  isomorphic thinking: PJR_noan (story recall's structure mapping lesioned), PJRA (relational analogy on, from MU's
#      own explanations: MU_EXPLAIN=own), and with SCHEMA=1 the schema experiments on minds with the parent's pointing
#      (P_rel, teach_relations_mw.py --goals 5): PJS (MU_SCHEMA=1), PJS_lesion (as many places, tried in the same
#      order, at random in reach: bound to no structure), PJA (the pointing without schemas); lives 0-9
#   G  generations: G3, G4 (as before) and the ratchet's lineage G3X, G4X (MU_RATCHET=1: the parent passes on all it
#      holds as its own); G1R (= L, alone), G3R, G4R, G3XR, G4XR; lives 0-9
#   A  the rest of the ablation table: PJR_gut, PJR_noins, SJR (the child alone), PR (no jump); lives 0-9
#   Every test pulled before (results/box5/prior: box4's) or finished here is not run again.
# Memory: a test starts only with NEED_GB free (default 34), RAMP s apart; at most BUILD_JOBS builds (default 6).
# Overrides (rehearsal): LIVES, LIVES45, GOALS, WORKERS, JOBS, DEV_TASKS, BUILD_TASKS, FINAL_TASKS, PE, NO_WB, PY, MW,
# SCHEMA (0: without the schema arms), NO_BUILDS.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}
LIVES=${LIVES:-"0 1 2 3 4 5 6 7 8 9"}; LIVES45=${LIVES45:-"0 1 2 3 4"}
GOALS=${GOALS:-20}; W=${WORKERS:-16}; J=${JOBS:-6}; PE=${PE:-10}; SCHEMA=${SCHEMA:-1}
R=results; B5=$R/box5; M=$B5/minds; MO=$B5/models; P0=$B5/prior; D=$B5/dev; X=$B5/ml45; L=$B5/logs
mkdir -p $M $MO $P0 $D $X $L
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/box5_queue.log; }
mark() { touch "$R/box5_stage_$1.done"; log "stage $1 done"; }
alive() { pgrep -fa "scripts/dev_eval_mw.py" | grep -v -- "--build-only" | grep -v "bash -c" | grep -vc pgrep; }
NEED=${NEED_GB:-34}; RAMP=${RAMP:-30}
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
pool() {    # the commands of file $1, at most $J tests at once (any on the box), each once its marker exists and
  local left next line mark_ cmd started n_alive free_ waited=0      # memory allows
  left=$(cat "$1")
  while [ -n "$left" ]; do
    next=""; started=0; n_alive=$(alive)
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      mark_=${line%%|*}; cmd=${line#*|}
      if [ -f "${mark_%.ok}.failed" ]; then log "skipped (its mind failed): ${cmd:0:80}"; continue; fi
      if [ $started = 0 ] && [ -f "$mark_" ] && [ "$n_alive" -lt "$J" ]; then
        free_=$(mem_free)
        if [ "$free_" -ge "$NEED" ] || [ "$n_alive" = 0 ]; then
          bash -c "$cmd" & started=1; waited=0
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
  wait
}
if [ ! -x "$MW" ]; then
  { command -v uv >/dev/null || pip install -q uv
    uv venv -q -p $PY --system-site-packages /tmp/mw312
    uv pip install -q --python $MW metaworld==3.1.1 packaging; } >> $R/box5_setup.log 2>&1
fi
$MW -c "import metaworld, mujoco, torch" >> $R/box5_setup.log 2>&1 || { log "setup FAILED"; mark MW; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/box5_setup.log 2>&1
[ "${NO_WB:-0}" = 1 ] || pgrep -f "wb_stream.py --name box5" > /dev/null || ( $PY scripts/wb_stream.py --name box5 --until $R/box5_stage_MW.done $B5 $R/box5_queue.log > $R/wb_stream_box5.txt 2>&1 & )
for f in $M/*.pkl; do [ -f "$f" ] && ! pgrep -f -- "--mind $f" > /dev/null && touch "${f%.pkl}.ok"; done   # ready
mark setup
DT=${DEV_TASKS:+--tasks $DEV_TASKS}; BT=${BUILD_TASKS:+--train-tasks $BUILD_TASKS}
ACT="MU_HONEST=1 MU_STRUCTURE=act MU_MOTOR=learned MU_REPEAT=1 MU_EVAL_BOTH=1"
scarce() {  # name parent playseed practiceseed envs...: a scarce child taught by a parent (OBS 5.192's recipe)
  local name=$1 parent=$2 ps=$3 pr=$4; shift 4
  env MU_HONEST=1 MU_MOTOR=learned MU_POKE_INNATE=0 MU_PLAY_TRIALS=1 MU_LIFT_TRIES=2 MU_POKE_REPEATS=0 \
    MU_PLAY_SEED=$ps MU_PRACTICE_SEED=$pr MU_PRACTICE_EPISODES=$PE MU_PARENT=$M/$parent.pkl "$@" \
    $MW scripts/dev_eval_mw.py --train dev $BT --build-only --mind $M/$name.pkl --out $L/build_$name.txt > $L/build_$name.log 2>&1 \
    && touch $M/$name.ok || { log "build $name FAILED"; touch $M/$name.failed; }
}
gen() {     # life lineage: G3 then G4 of a lineage ("" as before; "X" the ratchet), the same seeds as box3/box4
  local s=$1 x=$2 envs=""
  [ "$x" = X ] && envs="MU_RATCHET=1"
  if [ -f $M/P_s$s.ok ]; then [ -f $M/G3${x}_s$s.ok ] || scarce G3${x}_s$s P_s$s $((5000 + 100 * s)) $((6000 + 100 * s)) $envs; else touch $M/G3${x}_s$s.failed; fi
  if [ -f $M/G3${x}_s$s.ok ]; then [ -f $M/G4${x}_s$s.ok ] || scarce G4${x}_s$s G3${x}_s$s $((7000 + 100 * s)) $((8000 + 100 * s)) $envs; else touch $M/G4${x}_s$s.failed; fi
}
[ "${NO_BUILDS:-0}" = 1 ] || ( for s in $LIVES; do
    for x in "" X; do
      while [ "$(jobs -rp | wc -l)" -ge "${BUILD_JOBS:-6}" ]; do sleep 30; done
      gen $s "$x" &
    done
  done; wait ) &
if [ "$SCHEMA" = 1 ]; then       # the parent's pointing in the training scenes, five goals a task (OBS 5.217: two
                                 # left the wall schema's heights too narrow), added to each P mind
  ( for s in $LIVES; do
      [ -f $M/P_rel_s$s.ok ] && continue
      $MW scripts/teach_relations_mw.py --mind $M/P_s$s.pkl --out $M/P_rel_s$s.pkl --train dev --goals 5 > $L/teach_P_rel_s$s.log 2>&1 \
        && touch $M/P_rel_s$s.ok || { log "teach P_rel_s$s FAILED"; touch $M/P_rel_s$s.failed; }
    done ) &
fi
log "builds: G3, G4, G3X, G4X for lives $LIVES$([ "$SCHEMA" = 1 ] && echo "; the parent's pointing for P_rel")"

JF=$B5/jobs.txt; : > $JF
done_before() {   # out dir: finished before (pulled from box4, or here before a restart, both ways), or running now
  local own=${1%_s*}_own_s${1##*_s}
  if [ -f $P0/$1.txt ] && [ -f $P0/$own.txt ]; then cp $P0/$1.txt $P0/$own.txt $2/; log "pulled before: $1"; return 0; fi
  grep -q "^== " $2/$1.txt 2>/dev/null && grep -q "^== " $2/$own.txt 2>/dev/null && return 0
  pgrep -f -- "--out $2/$1.txt" > /dev/null && { log "running already: $1"; return 0; }
  return 1
}
dev() {   # out mind models envs...: the development split, both ways
  local out=$1 mind=$2 mo=$3; shift 3
  done_before $out $D && return
  local own=${out%_s*}_own_s${out##*_s}
  echo "$M/$mind.ok|env $ACT $* $MW scripts/dev_eval_mw.py $DT --goals $GOALS --workers $W --mind $M/$mind.pkl --models $MO/$mo --out $D/$out.txt --out-own $D/$own.txt > $L/dev_$out.log 2>&1 || echo \$(date -u +%H:%M:%S) dev $out FAILED >> $R/box5_queue.log" >> $JF
}
T=${FINAL_TASKS:-$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML45_V3['test']))")}
fin() {   # out mind models envs...: ML45's test tasks, 10 goals each, both ways (declared measurements)
  local out=$1 mind=$2 mo=$3; shift 3
  done_before $out $X && return
  local own=${out%_s*}_own_s${out##*_s}
  echo "$M/$mind.ok|env $ACT $* $MW scripts/dev_eval_mw.py --tasks $T --goals 10 --workers $W --mind $M/$mind.pkl --models $MO/$mo --out $X/$out.txt --out-own $X/$own.txt > $L/ml45_$out.log 2>&1 || echo \$(date -u +%H:%M:%S) ml45 $out FAILED >> $R/box5_queue.log" >> $JF
}
for s in $LIVES; do dev PJR_s$s P_s$s L_s$s MU_JUMP=1; done                       # (box4's: the reference)
for s in $LIVES; do                                                                # I
  dev PJRP_s$s P_s$s L_s$s MU_JUMP=1 MU_PERTURB=0.05
  dev PJRP_noins_s$s P_s$s L_s$s MU_JUMP=1 MU_PERTURB=0.05 MU_INSIGHT=0
done
for s in $LIVES45; do
  fin PJ45RP_s$s P45_s$s L45_s$s MU_JUMP=1 MU_PERTURB=0.05
  fin PJ45RP_noins_s$s P45_s$s L45_s$s MU_JUMP=1 MU_PERTURB=0.05 MU_INSIGHT=0
done
if [ "$SCHEMA" = 1 ]; then                                                         # T: the schemas first
  for s in $LIVES; do
    dev PJS_s$s P_rel_s$s L_s$s MU_JUMP=1 MU_EXPLAIN=both MU_SCHEMA=1
    dev PJS_lesion_s$s P_rel_s$s L_s$s MU_JUMP=1 MU_EXPLAIN=both MU_SCHEMA=lesion
    dev PJA_s$s P_rel_s$s L_s$s MU_JUMP=1 MU_EXPLAIN=both
  done
fi
for s in $LIVES; do
  dev PJR_noan_s$s P_s$s L_s$s MU_JUMP=1 MU_LESION=analogy
  dev PJRA_s$s P_s$s L_s$s MU_JUMP=1 MU_EXPLAIN=own
done
for s in $LIVES; do                                                                # G
  dev G1R_s$s L_s$s L_s$s
  dev PR_s$s P_s$s L_s$s
  dev G3R_s$s G3_s$s L_s$s
  dev G4R_s$s G4_s$s L_s$s
  dev G3XR_s$s G3X_s$s L_s$s
  dev G4XR_s$s G4X_s$s L_s$s
done
for s in $LIVES; do                                                                # A
  dev PJR_gut_s$s P_s$s L_s$s MU_JUMP=1 MU_LESION=gut
  dev PJR_noins_s$s P_s$s L_s$s MU_JUMP=1 MU_INSIGHT=0
  dev SJR_s$s S_s$s L_s$s MU_JUMP=1
done
pool $JF
wait
mark tests

# ---- the reports (pre-registered; each arm both ways)
rep() { $MW scripts/seeds_gate_mw.py --a "$1/$2_s*.txt" --b "$1/$3_s*.txt" > $B5/$4.txt 2>&1; }
for w in "" _own; do
  rep $D PJRP_noins$w PJRP$w what_insight_buys_world_moved$w
  rep $X PJ45RP_noins$w PJ45RP$w ml45_what_insight_buys_world_moved$w
  rep $D PJR_noan$w PJR$w what_story_analogy_buys$w; rep $D PJR$w PJRA$w what_relational_analogy_buys$w
  [ "$SCHEMA" = 1 ] && { rep $D PJR$w PJS$w what_schemas_buy$w; rep $D PJS_lesion$w PJS$w schemas_vs_lesion$w
                         rep $D PJA$w PJS$w schemas_vs_pointing$w; }
  rep $D G1R$w PR$w G2_vs_G1$w; rep $D PR$w G3R$w G3_vs_G2$w; rep $D G3R$w G4R$w G4_vs_G3$w; rep $D G1R$w G4R$w G4_vs_G1$w
  rep $D PR$w G3XR$w G3X_vs_G2$w; rep $D G3XR$w G4XR$w G4X_vs_G3X$w; rep $D G3R$w G3XR$w ratchet_G3$w
  rep $D G4R$w G4XR$w ratchet_G4$w
  rep $D PJR_gut$w PJR$w what_the_gut_buys$w; rep $D PJR_noins$w PJR$w what_insight_buys$w
  rep $D SJR$w PJR$w what_the_parent_buys$w; rep $D PR$w PJR$w what_the_jump_buys$w
done
rep $D PJRP_own PJRP what_the_repeat_buys_world_moved; rep $X PJ45RP_own PJ45RP ml45_what_the_repeat_buys_world_moved
mark MW
