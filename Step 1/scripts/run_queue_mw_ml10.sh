#!/usr/bin/env bash
# ML10, a second split of Meta-World with the same mind and settings (OBS 5.216, pre-registered): five lives each
# grown in ML10's ten training tasks only, tested on ML10's five test tasks (10 goals each, the meta-test protocol, the
# goal hidden), every test both ways (MU_EVAL_BOTH: with the repeat, NAME; as before, NAME_own). Disclosed: ML10's test
# tasks were used in development once (OBS 5.160-5.161, with oracle thought experiments and visible goals).
#   L10   honest play and practice in ML10's training tasks, learned motor skills, recorded; its own models (GPU)
#   P10   a scarce child taught by L10 (the recipe of OBS 5.192: P); S10 the same child alone
#   tests PJ10R (P10, the jump: the headline, declared now), PJ10R_gut (the gut lesioned), SJ10R (S10: what the parent
#         buys), L10R (L10 grown alone, no jump), all through L10's models
# On a box with a GPU, from "Step 1". Overrides (rehearsal): LIVES, GOALS, WORKERS, JOBS, PE, MS, NO_WB, PY, MW, NEED_GB.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}
LIVES=${LIVES:-"0 1 2 3 4"}; GOALS=${GOALS:-10}; W=${WORKERS:-16}; J=${JOBS:-6}; PE=${PE:-10}; MS=${MS:-20000}
R=results; T10=$R/ml10; M=$T10/minds; MO=$T10/models; X=$T10/test; L=$T10/logs; DA=$T10/data
mkdir -p $M $MO $X $L $DA
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/ml10_queue.log; }
mark() { touch "$R/ml10_stage_$1.done"; log "stage $1 done"; }
NEED=${NEED_GB:-34}
mem_free() {   # GB this box may still use (the container's cgroup limit, else MemAvailable)
  local max="" cur="" ina="" avail c
  if [ -f /sys/fs/cgroup/memory.max ]; then
    max=$(cat /sys/fs/cgroup/memory.max); cur=$(cat /sys/fs/cgroup/memory.current)
    ina=$(awk '/^inactive_file / {print $2}' /sys/fs/cgroup/memory.stat 2>/dev/null)
  fi
  avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo 2>/dev/null); [ -z "$avail" ] && avail=100000
  if [ -n "$max" ] && [ "$max" != max ] && [ "$max" -lt 1000000000000000 ]; then
    c=$(( (max - cur + ${ina:-0}) / 1073741824 )); [ $c -lt $avail ] && avail=$c
  fi
  echo $avail
}
alive() { pgrep -fa "scripts/dev_eval_mw.py" | grep -v -- "--build-only" | grep -v "bash -c" | grep -vc pgrep; }
pool() {    # the commands of file $1, at most $J tests at once, each once its marker exists and memory allows
  local left next line mark_ cmd started n_alive
  left=$(cat "$1")
  while [ -n "$left" ]; do
    next=""; started=0; n_alive=$(alive)
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      mark_=${line%%|*}; cmd=${line#*|}
      if [ -f "${mark_%.ok}.failed" ]; then log "skipped (its mind failed): ${cmd:0:80}"; continue; fi
      if [ $started = 0 ] && [ -f "$mark_" ] && [ "$n_alive" -lt "$J" ] && { [ "$(mem_free)" -ge "$NEED" ] || [ "$n_alive" = 0 ]; }; then
        bash -c "$cmd" & started=1; log "started: $(echo "$cmd" | grep -o -- '--out [^ ]*' | head -1 | sed 's#.*/##')"; continue
      fi
      next="$next$line"$'\n'
    done <<< "$left"
    left=$(printf "%s" "$next" | sed '/^$/d')
    [ -n "$left" ] && { if [ $started = 1 ]; then sleep ${RAMP:-30}; else sleep 10; fi; }
  done
  wait
}
if [ ! -x "$MW" ]; then
  { command -v uv >/dev/null || pip install -q uv
    uv venv -q -p $PY --system-site-packages /tmp/mw312
    uv pip install -q --python $MW metaworld==3.1.1 packaging; } >> $R/ml10_setup.log 2>&1
fi
$MW -c "import metaworld, mujoco, torch" >> $R/ml10_setup.log 2>&1 || { log "setup FAILED"; mark MW; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/ml10_setup.log 2>&1
[ "${NO_WB:-0}" = 1 ] || pgrep -f "wb_stream.py --name ml10" > /dev/null || ( $PY scripts/wb_stream.py --name ml10 --until $R/ml10_stage_MW.done $T10 $R/ml10_queue.log > $R/wb_stream_ml10.txt 2>&1 & )
TRAIN=$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML10_V3['train']))" 2>/dev/null)
TEST=$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML10_V3['test']))" 2>/dev/null)
[ -n "$TRAIN" ] && [ -n "$TEST" ] || { log "no ML10 task lists"; mark MW; exit 1; }
mark setup
HON="MU_HONEST=1 MU_POKE_REPEATS=3 MU_PLAY_TRIALS=3"                     # (OBS 5.190's L recipe)
models() {  # name seed: the life's world and hand models, trained on its own recorded experience
  local d=$DA/$1 o=$MO/$1 t
  mkdir -p $o; t=$(ls $d/*.npz 2>/dev/null | xargs -n1 basename | sed 's/\.npz$//' | paste -sd, -)
  [ -n "$t" ] || { log "no data for $1"; touch $MO/$1.failed; return 1; }
  $PY scripts/train_objworld_mw.py --data $d --tasks $t --out $o/objworld.pt --steps $MS --seed $2 > $o/train_objworld.txt 2>&1 &
  local p1=$!
  $PY scripts/train_hand5.py --data $d --tasks $t --out $o/hand.pt --steps $MS --seed $2 > $o/train_hand.txt 2>&1
  wait $p1
  [ -f $o/objworld.pt ] && [ -f $o/hand.pt ] && touch $MO/$1.ok || { log "models $1 FAILED"; touch $MO/$1.failed; }
}
build() {   # name envs...: one mind grown in ML10's training tasks only (single process)
  local name=$1; shift
  [ -f $M/$name.ok ] && return 0
  env "$@" MU_PRACTICE_EPISODES=$PE $MW scripts/dev_eval_mw.py --train all --train-tasks $TRAIN --build-only \
    --mind $M/$name.pkl --out $L/build_$name.txt > $L/build_$name.log 2>&1 && touch $M/$name.ok \
    || { log "build $name FAILED"; touch $M/$name.failed; return 1; }
}
go() {   # mind: ready for its tests (the mind and its life's models), or failed
  if [ -f $M/$1.ok ] && [ -f $MO/L10_s$2.ok ]; then touch $M/$1_go.ok; else touch $M/$1_go.failed; fi
}
for s in $LIVES; do
  SCARCE="MU_HONEST=1 MU_MOTOR=learned MU_PLAY_TRIALS=1 MU_LIFT_TRIES=2 MU_POKE_REPEATS=0 MU_PLAY_SEED=$((3000 + 100 * s)) MU_PRACTICE_SEED=$((4000 + 100 * s))"
  ( build L10_s$s $HON MU_MOTOR=learned MU_RECORD=$DA/L10_s$s MU_PLAY_SEED=$((1000 + 100 * s)) MU_PRACTICE_SEED=$((2000 + 100 * s)) \
      && { [ -f $MO/L10_s$s.ok ] || models L10_s$s $s; }
    go L10_s$s $s
    [ -f $M/L10_s$s.ok ] && build P10_s$s $SCARCE MU_PARENT=$M/L10_s$s.pkl; go P10_s$s $s ) &
  ( build S10_s$s $SCARCE
    while [ ! -f $MO/L10_s$s.ok ] && [ ! -f $MO/L10_s$s.failed ] && [ ! -f $M/L10_s$s.failed ]; do sleep 20; done
    go S10_s$s $s ) &
done
log "builds: L10 (then its models, then P10, taught by it) and S10, lives $LIVES"

JF=$T10/jobs.txt; : > $JF
ACT="MU_HONEST=1 MU_STRUCTURE=act MU_MOTOR=learned MU_REPEAT=1 MU_EVAL_BOTH=1"
test_() {   # out mind envs...: ML10's test tasks, both ways, through the life's models (L10's)
  local out=$1 mind=$2 s=${1##*_s}; shift 2
  grep -q "^== " $X/$out.txt 2>/dev/null && grep -q "^== " $X/${out%_s*}_own_s$s.txt 2>/dev/null && return
  echo "$M/${mind}_go.ok|env $ACT $* $MW scripts/dev_eval_mw.py --tasks $TEST --goals $GOALS --workers $W --mind $M/$mind.pkl --models $MO/L10_s$s --out $X/$out.txt --out-own $X/${out%_s*}_own_s$s.txt > $L/test_$out.log 2>&1 || echo \$(date -u +%H:%M:%S) test $out FAILED >> $R/ml10_queue.log" >> $JF
}
for s in $LIVES; do test_ PJ10R_s$s P10_s$s MU_JUMP=1; done
for s in $LIVES; do
  test_ PJ10R_gut_s$s P10_s$s MU_JUMP=1 MU_LESION=gut
  test_ SJ10R_s$s S10_s$s MU_JUMP=1
  test_ L10R_s$s L10_s$s
done
pool $JF
wait
mark tests
rep() { $MW scripts/seeds_gate_mw.py --a "$X/$1_s*.txt" --b "$X/$2_s*.txt" > $T10/$3.txt 2>&1; }
rep PJ10R_own PJ10R what_the_repeat_buys
for w in "" _own; do
  rep PJ10R_gut$w PJ10R$w what_the_gut_buys$w; rep SJ10R$w PJ10R$w what_the_parent_buys$w; rep L10R$w PJ10R$w taught_vs_grown$w
done
log "ML10: $($MW scripts/arms_report_mw.py $X "PJ10R:PJ10R_own" | head -1)"
mark MW
