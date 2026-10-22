#!/usr/bin/env bash
# The honest pipeline's two costs (OBS 5.192-5.193), measured and fixed, five lives per arm, the development split at
# 20 goals per life; then ML45 through a gate fixed in advance. On a box, from "Step 1", beside other work (the
# baselines run at lower priority).
#   L2       honest play and practice, learned motor skills, innate pokes (MU_POKE_INNATE=1) repeated 10 times for the
#            models; the life's experience recorded, its own models trained on it (GPU, model seed = life)
#   L2_gut   L2's minds, the gut lesioned
#   HPLAY    honest play, practice as before (structure from a copy of the simulator), the designed verbs
#   HPRAC    play as before, honest practice, the designed verbs (HPLAY and HPRAC through the old chosen models: which
#            half of the honest minds costs handle-pull-side and hammer)
#   gate     L2 against the seeds battery's base: kept if the pooled 95% CI's lower bound is above -0.03
#   final    if kept: ML45's five test tasks x 10 goals on L2_45's lives (all 45 training tasks), each through its own
#            models: MU, and the gut lesioned
# Rehearsal overrides: SEEDS, GOALS, WORKERS, JOBS, BUILD_TASKS, DEV_TASKS, FINAL_TASKS, PRACTICE_EPISODES, MODEL_STEPS,
# FINAL, FORCE_FINAL, NO_WB, PY, MW, OLD (the old models' folder).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}
SEEDS=${SEEDS:-"0 1 2 3 4"}; GOALS=${GOALS:-20}; W=${WORKERS:-16}; J=${JOBS:-5}; PE=${PRACTICE_EPISODES:-10}
MS=${MODEL_STEPS:-20000}; OLD=${OLD:-$HOME/igen_q/Step 1/results/box_mw/mw_learn}
R=results; L=$R/mw_fix; S0=$R/mw_seeds; mkdir -p $L/minds $L/dev $L/ml45 $L/logs $L/data $L/models
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/mwf_queue.log; }
mark() { touch "$R/mwf_stage_$1.done"; log "stage $1 done"; }
PIDS=()
alive() { local n=0 p; for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill -0 "$p" 2>/dev/null && n=$((n + 1)); done; echo $n; }
pool() {    # run the commands of file $1, $J at once, each as soon as its marker exists (marker|command)
  local left next line mark_ cmd
  left=$(cat "$1")
  while [ -n "$left" ]; do
    next=""
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      mark_=${line%%|*}; cmd=${line#*|}
      if [ -f "$mark_" ] && [ "$(alive)" -lt "$J" ]; then bash -c "$cmd" & PIDS+=($!); else next="$next$line"$'\n'; fi
    done <<< "$left"
    left=$(printf "%s" "$next" | sed '/^$/d')
    [ -n "$left" ] && sleep 10
  done
  local p; for p in "${PIDS[@]:-}"; do [ -n "$p" ] && wait "$p" 2>/dev/null; done; PIDS=()
}
$MW -c "import metaworld, mujoco, torch" > /dev/null 2>&1 || { log "setup FAILED"; mark MW; exit 1; }
[ -f "$OLD/objworld.pt" ] && [ -f "$OLD/hand.pt" ] || { log "old models missing in $OLD"; mark MW; exit 1; }
[ "${NO_WB:-0}" = 1 ] || ( $PY scripts/wb_stream.py --name mw_fix --until $R/mwf_stage_MW.done $L $R/mwf_queue.log > $R/wb_stream_mwf.txt 2>&1 & )
mark setup
B=${BUILD_TASKS:+--train-tasks $BUILD_TASKS}; DT=${DEV_TASKS:+--tasks $DEV_TASKS}
HON="MU_HONEST=1 MU_POKE_INNATE=1 MU_POKE_REPEATS=10 MU_PLAY_TRIALS=3"

models() {  # name seed: the life's world and hand models, trained on its own recorded experience (GPU)
  local d=$L/data/$1 o=$L/models/$1 t
  mkdir -p $o; t=$(ls $d/*.npz 2>/dev/null | xargs -n1 basename | sed 's/\.npz$//' | paste -sd, -)
  [ -n "$t" ] || { log "no data for $1"; touch $L/models/$1.failed; return 1; }
  $PY scripts/train_objworld_mw.py --data $d --tasks $t --out $o/objworld.pt --steps $MS --seed $2 > $o/train_objworld.txt 2>&1 &
  local p1=$!
  $PY scripts/train_hand5.py --data $d --tasks $t --out $o/hand.pt --steps $MS --seed $2 > $o/train_hand.txt 2>&1
  wait $p1
  [ -f $o/objworld.pt ] && [ -f $o/hand.pt ] && touch $L/models/$1.ok || { log "models $1 FAILED"; touch $L/models/$1.failed; }
}
build() {   # name train envs...: one life's mind (single process)
  local name=$1 train=$2; shift 2
  env "$@" MU_PRACTICE_EPISODES=$PE $MW scripts/dev_eval_mw.py --train $train $B --build-only --mind $L/minds/$name.pkl \
    --out $L/logs/build_$name.txt > $L/logs/build_$name.log 2>&1 && touch $L/minds/$name.ok || log "build $name FAILED"
}

# ---- minds, then each L2 life's models
for s in $SEEDS; do
  SEED_ENV="MU_PLAY_SEED=$((1000 + 100 * s)) MU_PRACTICE_SEED=$((2000 + 100 * s))"
  for name in L2 L2_45; do
    train=$([ $name = L2 ] && echo dev || echo all)
    ( build ${name}_s$s $train $HON MU_MOTOR=learned MU_RECORD=$L/data/${name}_s$s $SEED_ENV
      [ -f $L/minds/${name}_s$s.ok ] && models ${name}_s$s $s || touch $L/models/${name}_s$s.failed ) &
  done
  ( build HPLAY_s$s dev MU_HONEST_PLAY=1 MU_HONEST_PRACTICE=0 MU_POKE_INNATE=1 MU_PLAY_TRIALS=3 MU_MOTOR=designed $SEED_ENV ) &
  ( build HPRAC_s$s dev MU_HONEST_PLAY=0 MU_HONEST_PRACTICE=1 MU_MOTOR=designed $SEED_ENV ) &
done
log "minds: building L2, L2_45 (innate pokes x10, recorded), HPLAY, HPRAC; $(echo $SEEDS | wc -w) lives each"

# ---- dev: each run as soon as its mind (and models) exist
JF=$L/dev_jobs.txt; : > $JF
dev() {   # out marker mind models envs...
  local out=$1 mk=$2 mind=$3 mo=$4; shift 4
  echo "$mk|env $* $MW scripts/dev_eval_mw.py $DT --goals $GOALS --workers $W --mind $L/minds/$mind.pkl --models '$mo' --out $L/dev/$out.txt > $L/logs/dev_$out.log 2>&1 || echo \$(date -u +%H:%M:%S) dev $out FAILED >> $R/mwf_queue.log" >> $JF
}
for s in $SEEDS; do
  dev L2_s$s $L/models/L2_s$s.ok L2_s$s $L/models/L2_s$s $HON MU_MOTOR=learned
  dev L2_gut_s$s $L/models/L2_s$s.ok L2_s$s $L/models/L2_s$s $HON MU_MOTOR=learned MU_LESION=gut
  dev HPLAY_s$s $L/minds/HPLAY_s$s.ok HPLAY_s$s "$OLD" MU_MOTOR=designed
  dev HPRAC_s$s $L/minds/HPRAC_s$s.ok HPRAC_s$s "$OLD" MU_MOTOR=designed
done
pool $JF
for s in $SEEDS; do        # (analysis) how well each life's models read structure
  [ -f $L/models/L2_s$s.ok ] && $MW scripts/eval_mw_learned.py --models $L/models/L2_s$s --mind $L/minds/L2_s$s.pkl \
    --part probe --out $L/models/L2_s$s ${DEV_TASKS:+--tasks $DEV_TASKS --seeds 1} > $L/models/L2_s$s/eval.txt 2>&1 &
done
wait
mark dev

# ---- gate (fixed in advance, OBS 5.193)
KEEP=0
if $MW scripts/seeds_gate_mw.py --a "$S0/dev/base_s*.txt" --b "$L/dev/L2_s*.txt" --gate --margin 0.03 > $L/gate_L2.txt 2>&1; then
  KEEP=1; log "gate: L2 kept ($(tail -1 $L/gate_L2.txt))"
else
  log "gate: L2 NOT kept ($(tail -1 $L/gate_L2.txt))"
fi
$MW scripts/seeds_gate_mw.py --a "$L/dev/L2_gut_s*.txt" --b "$L/dev/L2_s*.txt" > $L/what_the_gut_buys.txt 2>&1
[ "${FORCE_FINAL:-0}" = 1 ] && KEEP=1                   # (rehearsal only)
mark gate

# ---- final: ML45's test tasks on L2_45's lives, each through its own models (only if kept)
if [ "${FINAL:-1}" = 1 ] && [ $KEEP = 1 ]; then
  T=${FINAL_TASKS:-$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML45_V3['test']))")}
  log "final: $T"
  FJ=$L/final_jobs.txt; : > $FJ
  for s in $SEEDS; do
    for arm in mu gut; do
      les=$([ $arm = gut ] && echo "MU_LESION=gut" || echo "")
      echo "$L/models/L2_45_s$s.ok|env $HON MU_MOTOR=learned $les $MW scripts/dev_eval_mw.py --tasks $T --goals 10 --workers $W --mind $L/minds/L2_45_s$s.pkl --models $L/models/L2_45_s$s --out $L/ml45/${arm}_s$s.txt > $L/logs/ml45_${arm}_s$s.log 2>&1" >> $FJ
    done
  done
  pool $FJ
  $MW scripts/seeds_gate_mw.py --a "$L/ml45/gut_s*.txt" --b "$L/ml45/mu_s*.txt" > $L/ml45_gut.txt 2>&1
  mark final
fi
wait
mark MW
