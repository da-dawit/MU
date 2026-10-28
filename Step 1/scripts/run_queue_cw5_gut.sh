#!/usr/bin/env bash
# MU-3 with the gut and the parent on CausalWorld (cw_gut; the second benchmark, stage 1): five lives, each with its
# own play (space A only), models, lives and tests. On a box, from "Step 1" (launch_cw5_gut.sh starts it,
# watch_cw5_gut.sh pulls). Per life s in SEEDS:
#   play     the grown MU's play: the four benchmark tasks 40 episodes, the other three 20 (P10 worlds and space A's
#            physics only: ICML2027_PLAN's 0.64M transitions a benchmark task, 3.5M in all), babble seed 5150 + 100 s,
#            worlds from 2,000,000 + 10,000 s. The child's play, a third of it (13 and 7 episodes): babble seed
#            5650 + 100 s, worlds from 2,500,000 + 10,000 s
#   models   the life's world and hand models, from the grown play (GPU; model seed s)
#   G1       the grown MU's life (cw_think_life5 --mind gut; seed s, worlds from 7,000,000 + 10,000 s): every try a story
#            and felt instances, in one memory
#   S        the child's life, alone: its own play's felt lifts, the life's models (seed 1000 + s, worlds from
#            7,500,000 + 10,000 s)
#   P        the same child (the same seeds and worlds), taught by G1: when a try goes badly it calls, and G1 shows its
#            good stories of the task (the first time) and shares its felt instances near the child's options
#   tests    G1, P, P_nogut (P's mind with MU_LESION=gut), S, each with its own felt memory and the life's models:
#            TASKS (pushing, picking) on every protocol x FINAL (20) worlds, the development worlds; the HEADLINE arms
#            (P, then G1) on the lockbox's worlds, LOCK (50) a protocol, touched once; HARD=1 adds pick_and_place and
#            stacking2 on the development worlds (about 45 min an arm and life), last
#   reports  report_cw5_gut.py: what the gut buys (P - P_nogut), what the parent buys (P - S), the taught child against
#            the grown (P - G1), per protocol and pooled, paired bootstrap; the lockbox headline against the nine
#            published agents
# Stage 2, learned grips (cw_motor; GRIPS "designed learned", either alone too): the same lives with grips learned by
# felt trial and error, no designed clip. The same plays and models; each life's worlds the upper half of its seeds
# (+5,000).
#   G1L      the grown MU's life with learned grips: GRIP_PLAY (3) rounds of play in PLAY_TASKS (pushing, picking),
#            every grip babbled, then the rounds; every try felt, a bad mark on a grip whose block swung, slipped or
#            dropped
#   SL       the child alone, learned grips: a third of the grip play (CHILD_GRIP_PLAY, 1 round)
#   PL       the same child taught by G1L: at its calls G1L also shows how (its felt grips near the child's)
#   tests    PL, PL_nogut, SL, G1L as the designed arms; PL and G1L (HEADLINE_L) on the lockbox. The report adds PL
#            against PL_nogut (the gut, learned grips), PL against SL (the parent, showing how) and PL against P
#            (learned against designed grips)
# First a smoke (after life 0's play and models): an 8-robot life and its child with it as parent, tested and
# lesioned, reported, with each grip in GRIPS. If it fails, the queue starts nothing more.
# Restartable: a job that finished before (its .ok) is skipped; a test resumes from its JSON (the protocols done). A
# failure is logged, its dependants are skipped; a restart tries them again.
# Load: a heavy job (play, life, test) starts only with NEED_GB free (default 40), RAMP s apart; at most JOBS heavy
# processes at once (default 4, counting any on the box), at most LIFE_JOBS of them lives (default 2: a life holds 4 x
# WORKERS simulators, about 30 GB), at most MODEL_JOBS model trainings (default 2, GPU).
# The box: Linux x86-64 with /venv/main/bin/python (torch, CUDA), a CUDA GPU of 16 GB or more (24 better), 160 CPUs or
# more (128 runs, slower), 128 GB of memory or more, 40 GB of free disk (the plays: about 2.7 GB a life). CausalWorld's
# own Python 3.8 is set up here if /tmp/cw38 is missing (check_causalworld.sh: uv, causal_world, numpy 1.23.5).
# Time, estimated from MU-3 v7's tests (the gut mind's own compute is about 1.8x v8's; not yet measured on the
# simulator): play 13 min and models 4 min a life; a life 35-55 min (3 rounds; pick_and_place and stacking2 are three
# quarters of it); a life with learned grips about the same (its mind's compute equals stage 1's) plus its play, 5-10
# min; the tests about 80 min a life and grip. With the designed grip alone about 6-9 h; with both grips (the default)
# about 11-17 h at LIFE_JOBS 2 (8-12 h at 3, on 192 CPUs or more); LIFE_TASKS=pushing,picking makes the lives about four
# times cheaper; HARD=1 adds about 4-5 h a grip. The smoke's and the first life's logs give the real pace (each
# episode's line ends with the seconds so far).
# Disk: a play starts only with DISK_GB free (default 4); a seed's raw plays are removed once its lives are done
# (KEEP_PLAYS=1 keeps them).
# Overrides (rehearsal): SEEDS, ROUNDS, WORKERS, FINAL, LOCK, TASKS, LIFE_TASKS, PLAY_EP, PLAY_EP2, CHILD_EP, CHILD_EP2,
# MODEL_STEPS, HABIT, HEADLINE, HEADLINE_L, HARD, GRIPS, GRIP_PLAY, CHILD_GRIP_PLAY, PLAY_TASKS, JOBS, LIFE_JOBS,
# MODEL_JOBS, NEED_GB, RAMP, IDLE, PY, CWPY, NO_WB, NO_SMOKE; CW_OUT (the results folder under results/, default
# cw5_gut; OBS 5.233: cw5_gut2).
#   bash scripts/run_queue_cw5_gut.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; export CW_PY=$CWPY
SEEDS=${SEEDS:-"0 1 2 3 4"}; ROUNDS=${ROUNDS:-3}; W=${WORKERS:-64}; FINAL=${FINAL:-20}; LOCK=${LOCK:-50}
TASKS=${TASKS:-"pushing picking"}; LIFE_TASKS=${LIFE_TASKS:-pushing,picking,pick_and_place,stacking2}
PE=${PLAY_EP:-40}; PE2=${PLAY_EP2:-20}; CE=${CHILD_EP:-13}; CE2=${CHILD_EP2:-7}; MS=${MODEL_STEPS:-20000}
HABIT=${HABIT:-"--hold_i 0 --tilt_grip 0"}; HEADLINE=${HEADLINE:-"P G1"}; HARD=${HARD:-0}
GRIPS=${GRIPS:-"designed learned"}; GP=${GRIP_PLAY:-3}; CGP=${CHILD_GRIP_PLAY:-1}; PLAY_TASKS=${PLAY_TASKS:-pushing,picking}
HEADLINE_L=${HEADLINE_L:-"PL G1L"}
J=${JOBS:-4}; LJ=${LIFE_JOBS:-2}; MJ=${MODEL_JOBS:-2}; NEED=${NEED_GB:-40}; RAMP=${RAMP:-30}; IDLE=${IDLE:-10}
BENCH=pushing,picking,stacking2,pick_and_place; OTHER=towers,general,creative_stacked_blocks; ALL7=$BENCH,$OTHER
PROT=P0,P1,P2,P3,P4,P5,P6,P7,P8,P9,P10,P11
R=results; CO=${CW_OUT:-cw5_gut}; G=$R/$CO; PD=$G/play; MO=$G/models; LV=$G/lives; TS=$G/tests; RP=$G/reports; LG=$G/logs; MK=$G/marks
SM=$G/smoke
mkdir -p $PD $MO $LV $TS $RP $LG $MK $SM
log() { echo "$(date -u +%H:%M:%S) $*" >> $LG/queue.log; }
mark() { touch "$R/${CO}_stage_$1.done"; log "stage $1 done"; }
n_lt=$(echo $LIFE_TASKS | tr , '\n' | grep -c .); n_pt=$(echo $PLAY_TASKS | tr , '\n' | grep -c .)
GPMAX=$GP; [ $CGP -gt $GPMAX ] && GPMAX=$CGP                # each life's worlds within its half of its 10,000 seeds
if [ $(((ROUNDS * n_lt + GPMAX * n_pt) * W)) -gt 5000 ] || [ $((PE * 64)) -gt 10000 ] || [ $((CE * 64)) -gt 10000 ]; then
  log "a life would draw more than 5,000 worlds (ROUNDS x tasks + grip play x play tasks, x WORKERS), or a play more than 10,000 (episodes x 64): its seeds would meet another life's"
  exit 1
fi
if [ -f $G/queue.pid ] && kill -0 "$(cat $G/queue.pid)" 2>/dev/null; then echo "the queue runs already"; exit 1; fi
echo $$ > $G/queue.pid; trap 'rm -f $G/queue.pid' EXIT
others() {   # processes of an earlier queue still at work on these results (not this queue's wrappers, not W&B)
  ps -eo args= | grep -F "$G/" | grep -v -e "bash -c" -e wb_stream -e run_queue_cw5_gut -e grep -e tail -e rsync | wc -l | tr -d ' '
}
while [ "$(others)" -gt 0 ]; do log "waiting for $(others) jobs of an earlier queue"; sleep 60; done

# ---- setup: CausalWorld's simulator (its own Python 3.8), W&B, what the box is
[ -x "$CWPY" ] || bash scripts/check_causalworld.sh > $LG/cw_setup.log 2>&1
$CWPY -c "import causal_world" >> $LG/cw_setup.log 2>&1 || { log "CausalWorld setup FAILED ($LG/cw_setup.log)"; mark ALL; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $LG/cw_setup.log 2>&1
$PY -c "import torch; assert torch.cuda.is_available()" 2>/dev/null || log "no GPU: models and minds run on the CPU (slow)"
{ echo "nproc $(nproc 2>/dev/null)"; cat /sys/fs/cgroup/cpu.max 2>/dev/null; lscpu 2>/dev/null | grep -E "Model name|MHz"
  free -g 2>/dev/null | sed -n 2p; cat /sys/fs/cgroup/memory.max 2>/dev/null; } >> $LG/cw_setup.log
rm -f $MK/*.failed $MK/*.run $MK/STOP                       # a restart tries every failure again
[ "${NO_WB:-0}" = 1 ] || pgrep -f "wb_stream.py --name $CO " > /dev/null || \
  ( $PY scripts/wb_stream.py --name $CO --until $R/${CO}_stage_ALL.done $MO $LV $TS $RP $LG $SM > $LG/wb_stream.txt 2>&1 & )
mark setup

# ---- the pool: each job once its dependencies are done, as the load allows
mem_free() {   # GB this box may still use: its cgroup's limit less what it uses (the page cache left out), else
  local max="" cur="" ina="" avail c       # MemAvailable (a container's /proc/meminfo shows the host's)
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
running() { ls $MK 2>/dev/null | grep -c "^$1.*\.run$"; }
heavy_box() { ps -eo args= | grep -E "scripts/(collect_objects5|cw_think_life5|cw_think_test5)\.py" | grep -v -e "bash -c" -e grep | wc -l | tr -d ' '; }
can_start() {  # kind: whether a job of this kind may start now
  local own box n free_
  case $1 in
    report) return 0;;
    models) [ "$(running models_)" -lt "$MJ" ]; return;;
  esac
  own=$(( $(running play_) + $(running life_) + $(running test_) + $(running smoke) ))
  box=$(heavy_box); n=$own; [ "$box" -gt "$n" ] && n=$box
  [ "$n" -lt "$J" ] || return 1
  [ "$1" = life ] && [ $(( $(running life_) + $(running smoke) )) -ge "$LJ" ] && return 1
  if [ "$1" = play ]; then          # a play writes about 1-3 GB: only with DISK_GB free (a box's disk may be 16 GB)
    local dfree; dfree=$(df -BG --output=avail . 2>/dev/null | tail -1 | tr -dc 0-9); dfree=${dfree:-1000}
    if [ "$dfree" -lt "${DISK_GB:-4}" ]; then
      waited=$((waited + 1)); [ $((waited % 60)) = 1 ] && log "waiting for disk: ${dfree} GB free"
      return 1
    fi
  fi
  free_=$(mem_free)
  if [ "$free_" -lt "$NEED" ] && [ "$n" -gt 0 ]; then
    waited=$((waited + 1)); [ $((waited % 60)) = 1 ] && log "waiting for memory: ${free_} GB free, $n running"
    return 1
  fi
  return 0
}
start() {      # name command: run it in the background; its .ok on success, its .failed (logged) otherwise
  local name=$1 cmd=$2
  ( touch $MK/$name.run
    if bash -c "$cmd"; then touch $MK/$name.ok; else log "$name FAILED (see $LG/$name.txt)"; touch $MK/$name.failed; fi
    rm -f $MK/$name.run ) &
  log "started $name (memory free $(mem_free) GB)"
}
run_pool() {   # the jobs of file $1 ("name|kind|dependencies|command" lines, by priority)
  local left next line name kind deps cmd d ready bad started waited=0
  left=$(cat "$1")
  while [ -n "$left" ]; do
    if [ -f $MK/STOP ]; then log "STOP: no new jobs; waiting for the running ones"; break; fi
    next=""; started=0
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      IFS='|' read -r name kind deps cmd <<< "$line"
      [ -f $MK/$name.ok ] && continue
      ready=1; bad=""
      for d in $deps; do
        [ -f $MK/$d.failed ] && bad=$d
        [ -f $MK/$d.ok ] || ready=0
      done
      if [ -n "$bad" ]; then log "skipped $name: $bad failed"; touch $MK/$name.failed; continue; fi
      if [ $started = 0 ] && [ $ready = 1 ] && can_start $kind; then start "$name" "$cmd"; started=1; continue; fi
      next="$next$line"$'\n'
    done <<< "$left"
    left=$(printf "%s" "$next" | sed '/^$/d')
    [ -n "$left" ] && { if [ $started = 1 ]; then sleep $RAMP; else sleep $IDLE; fi; }
  done
  wait
}
JF=$G/jobs.txt; : > $JF
job() {        # name kind "dependencies" command: one job, unless it finished before
  [ -f $MK/$1.ok ] && return
  echo "$1|$2|$3|$4" >> $JF
}
life_cmd() {   # life arm s: the command of one life (designed grip: G1, S, P; learned grips: G1L, SL, PL)
  local arm=$1 s=$2 plays seed ws parent="" grip=""
  case $arm in
    G1|G1L) plays=$PD/G_s$s; seed=$s; ws=$((7000000 + 10000 * s));;
    *)      plays=$PD/C_s$s; seed=$((1000 + s)); ws=$((7500000 + 10000 * s));;
  esac
  case $arm in            # learned grips: the upper half of the life's seeds; the grown plays three times the child
    *L) ws=$((ws + 5000)); grip="--grip learned --play_tasks $PLAY_TASKS --grip_play $([ $arm = G1L ] && echo $GP || echo $CGP)";;
  esac
  [ $arm = P ] && parent="--parent $LV/G1_s$s"
  [ $arm = PL ] && parent="--parent $LV/G1L_s$s"
  echo "$PY scripts/cw_think_life5.py --mind gut --tasks $LIFE_TASKS --workers $W --rounds $ROUNDS --model $MO/s$s/objworld.pt --hand $MO/s$s/hand.pt $HABIT $grip --out $LV/${arm}_s$s --plays $plays --seed $seed --world_seed0 $ws $parent > $LG/life_${arm}_s$s.txt 2>&1 && test -f $LV/${arm}_s$s/gut_mind.pkl"
}
test_cmd() {   # arm task s worlds extra name: one test of an arm's frozen mind (*_nogut: its gut lesioned)
  local arm=$1 task=$2 s=$3 n=$4 extra=$5 name=$6 life=${1%_nogut} les=""
  case $arm in *_nogut) les="MU_LESION=gut";; esac
  echo "env $les $PY scripts/cw_think_test5.py --task $task --protocols $PROT --final $n --model $MO/s$s/objworld.pt --hand $MO/s$s/hand.pt --gut $LV/${life}_s$s --plays $LV/${life}_s$s/felt_memory.pkl --out $TS --tag _${arm}_s$s $extra > $LG/$name.txt 2>&1"
}

S0=$(echo $SEEDS | awk '{print $1}')
for s in $SEEDS; do               # play and models first (each life its own seeds)
  job play_G_s$s play "" "$PY scripts/collect_objects5.py --tasks $BENCH --out $PD/G_s$s --n 64 --worlds P10 --spaces A --episodes $PE --seed $((5150 + 100 * s)) --world_seed0 $((2000000 + 10000 * s)) > $LG/play_G_s$s.txt 2>&1 && $PY scripts/collect_objects5.py --tasks $OTHER --out $PD/G_s$s --n 64 --worlds P10 --spaces A --episodes $PE2 --seed $((5150 + 100 * s)) --world_seed0 $((2000000 + 10000 * s)) >> $LG/play_G_s$s.txt 2>&1"
  job play_C_s$s play "" "$PY scripts/collect_objects5.py --tasks $BENCH --out $PD/C_s$s --n 64 --worlds P10 --spaces A --episodes $CE --seed $((5650 + 100 * s)) --world_seed0 $((2500000 + 10000 * s)) > $LG/play_C_s$s.txt 2>&1 && $PY scripts/collect_objects5.py --tasks $OTHER --out $PD/C_s$s --n 64 --worlds P10 --spaces A --episodes $CE2 --seed $((5650 + 100 * s)) --world_seed0 $((2500000 + 10000 * s)) >> $LG/play_C_s$s.txt 2>&1"
  job models_s$s models "play_G_s$s" "mkdir -p $MO/s$s && $PY scripts/train_objworld5.py --data $PD/G_s$s --tasks $ALL7 --out $MO/s$s/objworld.pt --steps $MS --seed $s > $LG/models_s$s.txt 2>&1 && $PY scripts/train_hand5.py --data $PD/G_s$s --tasks $ALL7 --out $MO/s$s/hand.pt --steps $MS --seed $s >> $LG/models_s$s.txt 2>&1"
done
SMOKE=smoke                       # the smoke: life 0's play and models, a tiny life and its child, tested and reported
if [ "${NO_SMOKE:-0}" = 1 ]; then SMOKE=""; else
  SL="$PY scripts/cw_think_life5.py --mind gut --smoke --tasks pushing,picking --model $MO/s$S0/objworld.pt --hand $MO/s$S0/hand.pt $HABIT"
  ST="$PY scripts/cw_think_test5.py --protocols P0 --final 4 --ep 40 --model $MO/s$S0/objworld.pt --hand $MO/s$S0/hand.pt --out $SM"
  SC=": > $LG/smoke.txt"
  case " $GRIPS " in *" designed "*)
    SC="$SC && $SL --out $SM/G1 --plays $PD/G_s$S0 --seed 0 --world_seed0 7950000 >> $LG/smoke.txt 2>&1 && $SL --out $SM/P --plays $PD/C_s$S0 --seed 1000 --world_seed0 7960000 --parent $SM/G1 >> $LG/smoke.txt 2>&1 && $ST --task pushing --gut $SM/G1 --plays $SM/G1/felt_memory.pkl --tag _G1_s0 >> $LG/smoke.txt 2>&1 && $ST --task pushing --gut $SM/P --plays $SM/P/felt_memory.pkl --tag _P_s0 >> $LG/smoke.txt 2>&1 && MU_LESION=gut $ST --task pushing --gut $SM/P --plays $SM/P/felt_memory.pkl --tag _P_nogut_s0 >> $LG/smoke.txt 2>&1";;
  esac
  case " $GRIPS " in *" learned "*)
    SC="$SC && $SL --grip learned --grip_play 1 --play_tasks pushing --out $SM/G1L --plays $PD/G_s$S0 --seed 0 --world_seed0 7970000 >> $LG/smoke.txt 2>&1 && $SL --grip learned --grip_play 1 --play_tasks pushing --out $SM/PL --plays $PD/C_s$S0 --seed 1000 --world_seed0 7980000 --parent $SM/G1L >> $LG/smoke.txt 2>&1 && $ST --task pushing --gut $SM/PL --plays $SM/PL/felt_memory.pkl --tag _PL_s0 >> $LG/smoke.txt 2>&1 && MU_LESION=gut $ST --task pushing --gut $SM/PL --plays $SM/PL/felt_memory.pkl --tag _PL_nogut_s0 >> $LG/smoke.txt 2>&1";;
  esac
  job smoke life "models_s$S0 play_C_s$S0" "{ $SC && $PY scripts/report_cw5_gut.py $SM > $LG/smoke_report.txt 2>&1; } || { touch $MK/STOP; false; }"
fi
episodes_of() {  # arm: the episodes of its whole life (its rounds, and with learned grips its play first)
  case $1 in G1L) echo $((ROUNDS * n_lt + GP * n_pt));; SL|PL) echo $((ROUNDS * n_lt + CGP * n_pt));; *) echo $((ROUNDS * n_lt));; esac
}
life_done() {  # a life saved whole after its last round, even if its marker was lost (a restart never lives it again)
  [ -f $LV/$1_s$2/gut_mind.pkl ] && [ "$(grep -c '"round"' $LV/$1_s$2/history.json 2>/dev/null)" = "$(episodes_of $1)" ]
}
GRIP_ORDER=""                         # the grips asked for, the learned first (the headline: OBS 5.219), so that if the
case " $GRIPS " in *" learned "*) GRIP_ORDER="learned";; esac      # box's credit ends, what decides the proof is in
case " $GRIPS " in *" designed "*) GRIP_ORDER="$GRIP_ORDER designed";; esac
arms_of() { [ $1 = learned ] && echo "G1L SL PL" || echo "G1 S P"; }
tarms_of() { [ $1 = learned ] && echo "PL PL_nogut SL G1L" || echo "P P_nogut S G1"; }
locks_of() { [ $1 = learned ] && echo "$HEADLINE_L" || echo "$HEADLINE"; }
ARMS=""; LOCKS=""; for g in $GRIP_ORDER; do ARMS="$ARMS $(arms_of $g)"; LOCKS="$LOCKS $(locks_of $g)"; done
ARMS=${ARMS# }; LOCKS=${LOCKS# }
for s in $SEEDS; do
  for arm in $ARMS; do life_done $arm $s && [ ! -f $MK/life_${arm}_s$s.ok ] && touch $MK/life_${arm}_s$s.ok && log "life ${arm}_s$s found whole"; done
done
for g in $GRIP_ORDER; do              # the lives: a grip's lives across the seeds before the next grip's; a child after
  for s in $SEEDS; do             # its parent
    for arm in $(arms_of $g); do
      case $arm in
        G1|G1L) job life_${arm}_s$s life "models_s$s play_G_s$s $SMOKE" "$(life_cmd $arm $s)";;   # (it reads
                                   # the grown play itself: on a resume the play is redone after its models)
        S|SL)   job life_${arm}_s$s life "models_s$s play_C_s$s $SMOKE" "$(life_cmd $arm $s)";;
        P)      job life_P_s$s life "models_s$s play_C_s$s life_G1_s$s $SMOKE" "$(life_cmd P $s)";;
        PL)     job life_PL_s$s life "models_s$s play_C_s$s life_G1L_s$s $SMOKE" "$(life_cmd PL $s)";;
      esac
    done
  done
done
test_arms() { for g in $GRIP_ORDER; do echo -n "$(tarms_of $g) "; done; }
for s in $SEEDS; do               # a seed's raw plays, once every life that reads them is done (and the smoke):
  deps=""; for arm in $ARMS; do deps="$deps life_${arm}_s$s"; done      # the tests read the lives' felt memories
  [ "$s" = "$S0" ] && deps="$deps $SMOKE"
  [ "${KEEP_PLAYS:-0}" = 1 ] || job clean_s$s report "$deps" "rm -r -- $PD/G_s$s $PD/C_s$s 2>/dev/null; true"
done
for g in $GRIP_ORDER; do              # the development worlds, a grip's tests across the seeds before the next grip's
  for s in $SEEDS; do
    for task in $TASKS; do
      for arm in $(tarms_of $g); do
        job test_${arm}_${task}_s$s test "life_${arm%_nogut}_s$s" "$(test_cmd $arm $task $s $FINAL "" test_${arm}_${task}_s$s)"
      done
    done
  done
done
for arm in $LOCKS; do             # the lockbox, touched once
  for s in $SEEDS; do
    for task in $TASKS; do
      job test_lock_${arm}_${task}_s$s test "life_${arm%_nogut}_s$s" "$(test_cmd $arm $task $s $LOCK --lockbox test_lock_${arm}_${task}_s$s)"
    done
  done
done
if [ "$HARD" = 1 ]; then          # pick-and-place and stacking2, last
  for s in $SEEDS; do
    for task in pick_and_place stacking2; do
      for arm in $(test_arms); do
        job test_${arm}_${task}_s$s test "life_${arm%_nogut}_s$s" "$(test_cmd $arm $task $s $FINAL "" test_${arm}_${task}_s$s)"
      done
    done
  done
fi
CPUS=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null)    # (cgroup v2; v1 below; nproc
[ -z "$CPUS" ] && CPUS=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null \
  | paste -sd' ' - | awk '$1 > 0 {print int($1 / $2)}')                                   # without OMP_NUM_THREADS,
CPUS=${CPUS:-$(env -u OMP_NUM_THREADS nproc 2>/dev/null || echo "?")}                       # which it obeys)
log "box: $CPUS CPUs (quota), $(mem_free 2>/dev/null || echo '?') GB free; $LJ lives of $W simulators at once, $J heavy jobs$([ "$CPUS" != "?" ] && [ "$CPUS" -lt $((LJ * W + 32)) ] && echo " (fewer CPUs than they want: slower)")"
log "jobs: $(wc -l < $JF | tr -d ' ') to run (lives $SEEDS: play, models, $ARMS; tests $TASKS$([ "$HARD" = 1 ] && echo " + pick_and_place stacking2"); lockbox $LOCKS)"
run_pool $JF
mark tests

# ---- the reports (pre-registered comparisons; the lockbox headline)
$PY scripts/report_cw5_gut.py $TS > $RP/report.txt 2>&1 || log "report FAILED"
log "report: $(grep -c '' $RP/report.txt) lines in $RP/report.txt"
mark ALL
