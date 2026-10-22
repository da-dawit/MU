#!/usr/bin/env bash
# The learned-motor battery (OBS 5.190, pre-registered): MU with nothing from the simulator's insides in play or
# practice (MU_HONEST=1), doing its verbs the ways it learned in play (MU_MOTOR=learned), each life seeing through world
# and hand models trained on its own experience (no model pair chosen). Five lives per arm, the development split at 20
# goals per life; then ML45 through a gate fixed in advance. On a box, from "Step 1"; started by launch_mw_learned.sh.
#   L          honest play and practice, learned motor skills; the life's experience recorded, its own models trained
#              on it (GPU, model seed = life)
#   L_gut      L's minds, the gut lesioned (no felt values: a verb is done the way of the best recalled story)
#   L_analogy  L's minds, analogy lesioned (stories recalled whatever their structure)
#   L_random   L's minds, a new way every try (the floor: what learning how buys)
#   H          honest play and practice with the designed verbs, seeing through L's models of the same life
#   P          a child with scarce play (one try per goal and verb, two lifts, no repeated pokes; its own seeds) who
#              practises with the same life's grown L mind as its parent: it shows its stories (and the ways they were
#              done), shares its felt instances, and shows how it takes hold of things like the child's (mw_parent)
#   S          the same scarce child alone (what the parent buys: P against S; both through L's models)
#   gates      H against the seeds battery's base lives (play in a copy of the simulator, designed verbs, the chosen
#              model pair): kept if the pooled 95% CI's lower bound is above -0.03 (no worse by more than 0.03); then
#              L against H, likewise
#   final      if both are kept: ML45's five test tasks x 10 goals on L45's lives (all 45 training tasks), each through
#              its own models: MU, and the gut lesioned
# EXTRA: MU_* settings added to every arm (e.g. what the brake battery kept). Rehearsal overrides: SEEDS, GOALS, WORKERS,
# JOBS, BUILD_TASKS, DEV_TASKS, FINAL_TASKS, PRACTICE_EPISODES, MODEL_STEPS, FINAL, FORCE_FINAL, NO_WB, PY, MW.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}
SEEDS=${SEEDS:-"0 1 2 3 4"}; GOALS=${GOALS:-20}; W=${WORKERS:-16}; J=${JOBS:-14}; PE=${PRACTICE_EPISODES:-10}
MS=${MODEL_STEPS:-20000}; EXTRA=${EXTRA:-}
R=results; L=$R/mw_learned; S0=$R/mw_seeds; mkdir -p $L/minds $L/dev $L/ml45 $L/logs $L/data $L/models
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/mwl_queue.log; }
mark() { touch "$R/mwl_stage_$1.done"; log "stage $1 done"; }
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
if [ ! -x "$MW" ]; then
  { command -v uv >/dev/null || pip install -q uv
    uv venv -q -p $PY --system-site-packages /tmp/mw312
    uv pip install -q --python $MW metaworld==3.1.1 packaging; } >> $R/mwl_setup.log 2>&1
fi
$MW -c "import metaworld, mujoco, torch" >> $R/mwl_setup.log 2>&1 || { log "setup FAILED"; mark MW; exit 1; }
$PY -c "import torch; assert torch.cuda.is_available()" 2>/dev/null || log "no GPU: models train on the CPU (slow)"
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/mwl_setup.log 2>&1
[ "${NO_WB:-0}" = 1 ] || ( $PY scripts/wb_stream.py --name mw_learned --until $R/mwl_stage_MW.done $L $R/mwl_queue.log > $R/wb_stream_mwl.txt 2>&1 & )
mark setup
B=${BUILD_TASKS:+--train-tasks $BUILD_TASKS}; DT=${DEV_TASKS:+--tasks $DEV_TASKS}
HON="MU_HONEST=1 MU_POKE_REPEATS=3 MU_PLAY_TRIALS=3"

models() {  # name seed: the life's world and hand models, trained on its own recorded experience (GPU)
  local d=$L/data/$1 o=$L/models/$1 t
  mkdir -p $o; t=$(ls $d/*.npz 2>/dev/null | xargs -n1 basename | sed 's/\.npz$//' | paste -sd, -)
  [ -n "$t" ] || { log "no data for $1"; return 1; }
  $PY scripts/train_objworld_mw.py --data $d --tasks $t --out $o/objworld.pt --steps $MS --seed $2 > $o/train_objworld.txt 2>&1 &
  local p1=$!
  $PY scripts/train_hand5.py --data $d --tasks $t --out $o/hand.pt --steps $MS --seed $2 > $o/train_hand.txt 2>&1
  wait $p1
  [ -f $o/objworld.pt ] && [ -f $o/hand.pt ] && touch $L/models/$1.ok || { log "models $1 FAILED"; touch $L/models/$1.failed; }
}

# ---- minds (single-process each, all at once), then each L life's models
for s in $SEEDS; do
  for name in L L45; do
    train=$([ $name = L ] && echo dev || echo all)
    ( env $HON MU_MOTOR=learned MU_RECORD=$L/data/${name}_s$s MU_PLAY_SEED=$((1000 + 100 * s)) \
        MU_PRACTICE_SEED=$((2000 + 100 * s)) MU_PRACTICE_EPISODES=$PE $EXTRA $MW scripts/dev_eval_mw.py --train $train $B \
        --build-only --mind $L/minds/${name}_s$s.pkl --out $L/logs/build_${name}_s$s.txt > $L/logs/build_${name}_s$s.log 2>&1 \
        && touch $L/minds/${name}_s$s.ok || { log "build $name s$s FAILED"; touch $L/models/${name}_s$s.failed; }
      [ -f $L/minds/${name}_s$s.ok ] && models ${name}_s$s $s ) &
  done
  SCARCE="MU_HONEST=1 MU_MOTOR=learned MU_PLAY_TRIALS=1 MU_LIFT_TRIES=2 MU_POKE_REPEATS=0 MU_PLAY_SEED=$((3000 + 100 * s)) MU_PRACTICE_SEED=$((4000 + 100 * s)) MU_PRACTICE_EPISODES=$PE"
  ( env $SCARCE $EXTRA $MW scripts/dev_eval_mw.py --train dev $B --build-only --mind $L/minds/S_s$s.pkl \
      --out $L/logs/build_S_s$s.txt > $L/logs/build_S_s$s.log 2>&1 && touch $L/minds/S_s$s.ok || log "build S s$s FAILED"
    while [ ! -f $L/models/L_s$s.ok ] && [ ! -f $L/models/L_s$s.failed ]; do sleep 10; done
    [ -f $L/minds/S_s$s.ok ] && [ -f $L/models/L_s$s.ok ] && touch $L/minds/S_s$s.ready ) &
  ( while [ ! -f $L/minds/L_s$s.ok ] && [ ! -f $L/models/L_s$s.failed ]; do sleep 10; done   # the parent: L, grown
    [ -f $L/minds/L_s$s.ok ] && env $SCARCE $EXTRA MU_PARENT=$L/minds/L_s$s.pkl $MW scripts/dev_eval_mw.py --train dev $B \
      --build-only --mind $L/minds/P_s$s.pkl --out $L/logs/build_P_s$s.txt > $L/logs/build_P_s$s.log 2>&1 \
      && touch $L/minds/P_s$s.ok || log "build P s$s FAILED"
    while [ ! -f $L/models/L_s$s.ok ] && [ ! -f $L/models/L_s$s.failed ]; do sleep 10; done
    [ -f $L/minds/P_s$s.ok ] && [ -f $L/models/L_s$s.ok ] && touch $L/minds/P_s$s.ready ) &
  ( env $HON MU_MOTOR=designed MU_PLAY_SEED=$((1000 + 100 * s)) MU_PRACTICE_SEED=$((2000 + 100 * s)) \
      MU_PRACTICE_EPISODES=$PE $EXTRA $MW scripts/dev_eval_mw.py --train dev $B --build-only --mind $L/minds/H_s$s.pkl \
      --out $L/logs/build_H_s$s.txt > $L/logs/build_H_s$s.log 2>&1 && touch $L/minds/H_s$s.ok || log "build H s$s FAILED"
    while [ ! -f $L/models/L_s$s.ok ] && [ ! -f $L/models/L_s$s.failed ]; do sleep 10; done
    [ -f $L/minds/H_s$s.ok ] && [ -f $L/models/L_s$s.ok ] && touch $L/minds/H_s$s.ready ) &
done
log "minds: building L, L45 (honest play and practice, learned motor skills, recorded) and H (honest, designed verbs), $(echo $SEEDS | wc -w) lives each; models as each life's experience lands"

# ---- dev: each run as soon as its mind and models exist
JF=$L/dev_jobs.txt; : > $JF
dev() {   # out marker mind models envs...
  local out=$1 mk=$2 mind=$3 mo=$4; shift 4
  echo "$mk|env $HON $EXTRA $* $MW scripts/dev_eval_mw.py $DT --goals $GOALS --workers $W --mind $L/minds/$mind.pkl --models $L/models/$mo --out $L/dev/$out.txt > $L/logs/dev_$out.log 2>&1 || echo \$(date -u +%H:%M:%S) dev $out FAILED >> $R/mwl_queue.log" >> $JF
}
for s in $SEEDS; do
  dev L_s$s $L/models/L_s$s.ok L_s$s L_s$s MU_MOTOR=learned
  dev L_gut_s$s $L/models/L_s$s.ok L_s$s L_s$s MU_MOTOR=learned MU_LESION=gut
  dev L_analogy_s$s $L/models/L_s$s.ok L_s$s L_s$s MU_MOTOR=learned MU_LESION=analogy
  dev L_random_s$s $L/models/L_s$s.ok L_s$s L_s$s MU_MOTOR=random
  dev H_s$s $L/minds/H_s$s.ready H_s$s L_s$s MU_MOTOR=designed
  dev P_s$s $L/minds/P_s$s.ready P_s$s L_s$s MU_MOTOR=learned
  dev S_s$s $L/minds/S_s$s.ready S_s$s L_s$s MU_MOTOR=learned
done
pool $JF
for s in $SEEDS; do        # (analysis) how well each life's models read structure, against the simulator's own reading
  [ -f $L/models/L_s$s.ok ] && $MW scripts/eval_mw_learned.py --models $L/models/L_s$s --mind $L/minds/L_s$s.pkl \
    --part probe --out $L/models/L_s$s ${DEV_TASKS:+--tasks $DEV_TASKS --seeds 1} > $L/models/L_s$s/eval.txt 2>&1 &
done
wait
mark dev

# ---- gates (fixed in advance, OBS 5.190)
gate() {  # a b out: kept if the pooled 95% CI's lower bound of b - a is above -0.03
  $MW scripts/seeds_gate_mw.py --a "$1" --b "$2" --gate --margin 0.03 > $3 2>&1
}
KEEP=0
if gate "$S0/dev/base_s*.txt" "$L/dev/H_s*.txt" $L/gate_H.txt; then
  log "gate: honest play kept ($(tail -1 $L/gate_H.txt))"
  if gate "$L/dev/H_s*.txt" "$L/dev/L_s*.txt" $L/gate_L.txt; then
    KEEP=1; log "gate: learned motor skills kept ($(tail -1 $L/gate_L.txt))"
  else
    log "gate: learned motor skills NOT kept ($(tail -1 $L/gate_L.txt))"
  fi
else
  log "gate: honest play NOT kept ($(tail -1 $L/gate_H.txt))"
fi
$MW scripts/seeds_gate_mw.py --a "$L/dev/L_gut_s*.txt" --b "$L/dev/L_s*.txt" > $L/what_the_gut_buys.txt 2>&1
$MW scripts/seeds_gate_mw.py --a "$L/dev/L_analogy_s*.txt" --b "$L/dev/L_s*.txt" > $L/what_analogy_buys.txt 2>&1
$MW scripts/seeds_gate_mw.py --a "$L/dev/L_random_s*.txt" --b "$L/dev/L_s*.txt" > $L/what_learning_how_buys.txt 2>&1
$MW scripts/seeds_gate_mw.py --a "$S0/dev/base_s*.txt" --b "$L/dev/L_s*.txt" > $L/L_vs_base.txt 2>&1
$MW scripts/seeds_gate_mw.py --a "$L/dev/S_s*.txt" --b "$L/dev/P_s*.txt" > $L/what_the_parent_buys.txt 2>&1
$MW scripts/seeds_gate_mw.py --a "$L/dev/S_s*.txt" --b "$L/dev/L_s*.txt" > $L/what_full_play_buys.txt 2>&1
[ "${FORCE_FINAL:-0}" = 1 ] && KEEP=1                   # (rehearsal only)
mark gate

# ---- final: ML45's test tasks on L45's lives, each through its own models (only if both gates passed)
if [ "${FINAL:-1}" = 1 ] && [ $KEEP = 1 ]; then
  T=${FINAL_TASKS:-$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML45_V3['test']))")}
  log "final: $T"
  FJ=$L/final_jobs.txt; : > $FJ
  for s in $SEEDS; do
    echo "$L/models/L45_s$s.ok|env $HON $EXTRA MU_MOTOR=learned $MW scripts/dev_eval_mw.py --tasks $T --goals 10 --workers $W --mind $L/minds/L45_s$s.pkl --models $L/models/L45_s$s --out $L/ml45/mu_s$s.txt > $L/logs/ml45_mu_s$s.log 2>&1" >> $FJ
    echo "$L/models/L45_s$s.ok|env $HON $EXTRA MU_MOTOR=learned MU_LESION=gut $MW scripts/dev_eval_mw.py --tasks $T --goals 10 --workers $W --mind $L/minds/L45_s$s.pkl --models $L/models/L45_s$s --out $L/ml45/gut_s$s.txt > $L/logs/ml45_gut_s$s.log 2>&1" >> $FJ
  done
  pool $FJ
  $MW scripts/seeds_gate_mw.py --a "$L/ml45/gut_s*.txt" --b "$L/ml45/mu_s*.txt" > $L/ml45_gut.txt 2>&1
  mark final
fi
wait
mark MW
