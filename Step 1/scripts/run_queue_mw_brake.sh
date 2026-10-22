#!/usr/bin/env bash
# The brake battery (OBS 5.186, pre-registered): the MU jump with the concept of "done" as its brake, five lives per arm,
# the honest pipeline, the development split at 20 goals per life; then ML45 through a gate fixed in advance. On a box,
# from "Step 1"; started by launch_mw_brake.sh, which uploads the seeds battery's jump lives and base results.
#   setup   a Meta-World 3.1.1 venv on /venv/main's torch; one W&B stream
#   A       the seeds battery's five jump lives, each taught "done" afterwards (teach_done_mw.py, 2 episodes per task),
#           tested with the brake (MU_JUMP=1 MU_DONE_USE=brake) and without it (MU_JUMP=1 MU_DONE=0): the brake alone
#   B       five new lives (seeds as before) that practise with the parent naming success (MU_NAMING=1), the jump and
#           the brake, tested with the brake; and five all-45 lives of the same, for ML45
#   C       B's lives, then shown by the parent where goals are in the training scenes (teach_relations_mw.py), tested
#           with the brake and the jump's analogy (mw_relate); C_lesion the same with the analogy's structure mapping
#           lesioned (MU_RELATE_LESION=1)
#   D       C, with analogy also from the first episode (MU_RELATE_PRIOR=1: a free thing brought in turn to where the
#           relation puts the goal and to places seen); D_lesion the same with structure mapping lesioned; D_own with
#           only the explanations MU made itself in practice (insight; MU_EXPLAIN=own): what the parent's pointing buys
#   gate    B against base (the seeds battery's base lives), kept only if the pooled 95% CI is above zero; then D
#           against B, kept likewise (OBS 5.189). If B is not kept, D against base.
#   final   ML45's five test tasks x 10 goals on the kept configuration's all-45 lives (D: C45 with the prior; or B45):
#           MU, the brake off, the jump off; with D also structure mapping lesioned and MU's own explanations
# Rehearsal overrides: SEEDS, GOALS, WORKERS, JOBS, BUILD_TASKS, DEV_TASKS, FINAL_TASKS, PRACTICE_EPISODES, TEACH_EPISODES,
# FINAL, NO_WB, PY, MW.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}
SEEDS=${SEEDS:-"0 1 2 3 4"}; GOALS=${GOALS:-20}; W=${WORKERS:-16}; J=${JOBS:-8}; PE=${PRACTICE_EPISODES:-10}
TE=${TEACH_EPISODES:-2}
R=results; L=$R/mw_brake; S0=$R/mw_seeds; M=$R/box_mw/mw_learn; mkdir -p $L/minds $L/dev $L/ml45 $L/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/mwb_queue.log; }
mark() { touch "$R/mwb_stage_$1.done"; log "stage $1 done"; }
PIDS=()
alive() { local n=0 p; for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill -0 "$p" 2>/dev/null && n=$((n + 1)); done; echo $n; }
pool() {    # run the commands of file $1, $J at once, each as soon as its mind is ready (marker|command)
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
    uv pip install -q --python $MW metaworld==3.1.1 packaging; } >> $R/mwb_setup.log 2>&1
fi
$MW -c "import metaworld, mujoco, torch" >> $R/mwb_setup.log 2>&1 || { log "setup FAILED"; mark MW; exit 1; }
[ -f $M/objworld.pt ] && [ -f $M/hand.pt ] || { log "models missing in $M"; mark MW; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/mwb_setup.log 2>&1
[ "${NO_WB:-0}" = 1 ] || ( $PY scripts/wb_stream.py --name mw_brake --until $R/mwb_stage_MW.done $L $R/mwb_queue.log > $R/wb_stream_mwb.txt 2>&1 & )
mark setup
B=${BUILD_TASKS:+--train-tasks $BUILD_TASKS}; DT=${DEV_TASKS:+--tasks $DEV_TASKS}

# ---- minds: A's taught copies, B's new lives (single-process each, all at once)
for s in $SEEDS; do
  ( $MW scripts/teach_done_mw.py --mind $S0/minds/jump_s$s.pkl --out $L/minds/A_s$s.pkl --episodes $TE \
      > $L/logs/teach_A_s$s.txt 2>&1 && touch $L/minds/A_s$s.ok || log "teach A s$s FAILED" ) &
  for train in dev all; do
    name=$([ $train = dev ] && echo B || echo B45)
    ( env MU_NAMING=1 MU_JUMP=1 MU_DONE_USE=brake MU_PLAY_SEED=$((1000 + 100 * s)) MU_PRACTICE_SEED=$((2000 + 100 * s)) \
        MU_PRACTICE_EPISODES=$PE $MW scripts/dev_eval_mw.py --train $train $B --build-only --mind $L/minds/${name}_s$s.pkl \
        --out $L/logs/build_${name}_s$s.txt > $L/logs/build_${name}_s$s.log 2>&1 && touch $L/minds/${name}_s$s.ok \
        || log "build $name s$s FAILED"
      cn=$([ $train = dev ] && echo C || echo C45)                      # then the parent shows where goals are
      [ -f $L/minds/${name}_s$s.ok ] && $MW scripts/teach_relations_mw.py --mind $L/minds/${name}_s$s.pkl \
        --out $L/minds/${cn}_s$s.pkl --train $train > $L/logs/teach_${cn}_s$s.txt 2>&1 && touch $L/minds/${cn}_s$s.ok \
        || log "teach $cn s$s FAILED" ) &
  done
done
log "minds: teaching A and building B, B45 ($(echo $SEEDS | wc -w) lives each); dev runs start as minds appear"

# ---- dev: each run as soon as its mind exists
JF=$L/dev_jobs.txt; : > $JF
dev() {   # out mind envs...
  local out=$1 mind=$2; shift 2
  echo "$L/minds/$mind.ok|env $* $MW scripts/dev_eval_mw.py $DT --goals $GOALS --workers $W --mind $L/minds/$mind.pkl --models $M --out $L/dev/$out.txt > $L/logs/dev_$out.log 2>&1 || echo \$(date -u +%H:%M:%S) dev $out FAILED >> $R/mwb_queue.log" >> $JF
}
for s in $SEEDS; do
  dev A_brake_s$s A_s$s MU_JUMP=1 MU_DONE_USE=brake
  dev A_nobrake_s$s A_s$s MU_JUMP=1 MU_DONE=0
  dev B_s$s B_s$s MU_JUMP=1 MU_DONE_USE=brake
  dev C_s$s C_s$s MU_JUMP=1 MU_DONE_USE=brake
  dev C_lesion_s$s C_s$s MU_JUMP=1 MU_DONE_USE=brake MU_RELATE_LESION=1
  dev D_s$s C_s$s MU_JUMP=1 MU_DONE_USE=brake MU_RELATE_PRIOR=1
  dev D_lesion_s$s C_s$s MU_JUMP=1 MU_DONE_USE=brake MU_RELATE_PRIOR=1 MU_RELATE_LESION=1
  dev D_own_s$s C_s$s MU_JUMP=1 MU_DONE_USE=brake MU_RELATE_PRIOR=1 MU_EXPLAIN=own
done
pool $JF
mark dev

# ---- gate (fixed in advance): B against the seeds battery's base lives
if $MW scripts/seeds_gate_mw.py --a "$S0/dev/base_s*.txt" --b "$L/dev/B_s*.txt" --gate > $L/gate_B.txt 2>&1; then
  KEEP=1; log "gate: B is kept ($(tail -1 $L/gate_B.txt))"
else
  KEEP=0; log "gate: B is not kept ($(tail -1 $L/gate_B.txt))"
fi
CFG=B; AGAINST=$([ $KEEP = 1 ] && echo "$L/dev/B_s*.txt" || echo "$S0/dev/base_s*.txt")
if $MW scripts/seeds_gate_mw.py --a "$AGAINST" --b "$L/dev/D_s*.txt" --gate > $L/gate_D.txt 2>&1; then
  CFG=D; KEEP=1; log "gate: analogy (D) is kept ($(tail -1 $L/gate_D.txt))"
else
  log "gate: analogy (D) is not kept ($(tail -1 $L/gate_D.txt))"
fi
echo $CFG > $L/final_config.txt
$MW scripts/seeds_gate_mw.py --a "$L/dev/C_lesion_s*.txt" --b "$L/dev/C_s*.txt" > $L/what_structure_mapping_buys.txt 2>&1
$MW scripts/seeds_gate_mw.py --a "$L/dev/D_lesion_s*.txt" --b "$L/dev/D_s*.txt" > $L/what_structure_mapping_buys_D.txt 2>&1
$MW scripts/seeds_gate_mw.py --a "$L/dev/D_own_s*.txt" --b "$L/dev/D_s*.txt" > $L/what_the_parents_pointing_buys.txt 2>&1
$MW scripts/seeds_gate_mw.py --a "$L/dev/B_s*.txt" --b "$L/dev/C_s*.txt" > $L/C_vs_B.txt 2>&1
$MW scripts/seeds_gate_mw.py --a "$L/dev/C_s*.txt" --b "$L/dev/D_s*.txt" > $L/D_vs_C.txt 2>&1
$MW scripts/seeds_gate_mw.py --a "$L/dev/A_nobrake_s*.txt" --b "$L/dev/A_brake_s*.txt" > $L/what_the_brake_buys.txt 2>&1
$MW scripts/seeds_gate_mw.py --a "$S0/dev/jump_s*.txt" --b "$L/dev/B_s*.txt" > $L/B_vs_jump.txt 2>&1
mark gate

# ---- final: ML45's test tasks on B's all-45 lives (only if B was kept)
if [ "${FINAL:-1}" = 1 ] && [ $KEEP = 1 ]; then
  T=${FINAL_TASKS:-$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML45_V3['test']))")}
  log "final ($CFG): $T"
  FJ=$L/final_jobs.txt; : > $FJ
  for s in $SEEDS; do
    wait                                                                 # (the all-45 builds)
    MN=$([ $CFG = D ] && echo C45 || echo ${CFG}45); PR=$([ $CFG = D ] && echo "MU_RELATE_PRIOR=1" || echo "")
    m=$L/minds/${MN}_s$s.pkl; [ -f $L/minds/${MN}_s$s.ok ] || { log "no mind ${MN}_s$s"; continue; }
    fin() { echo "$L/minds/${MN}_s$s.ok|env $2 $MW scripts/dev_eval_mw.py --tasks $T --goals 10 --workers $W --mind $m --models $M --out $L/ml45/$1_s$s.txt > $L/logs/ml45_$1_s$s.log 2>&1" >> $FJ; }
    fin mu "MU_JUMP=1 MU_DONE_USE=brake $PR"
    fin brake_off "MU_JUMP=1 MU_DONE=0 $PR"
    fin jump_off "MU_JUMP=0 $PR"
    if [ $CFG = D ]; then
      fin relate_lesion "MU_JUMP=1 MU_DONE_USE=brake $PR MU_RELATE_LESION=1"
      fin own "MU_JUMP=1 MU_DONE_USE=brake $PR MU_EXPLAIN=own"
    fi
  done
  pool $FJ
  $MW scripts/seeds_gate_mw.py --a "$L/ml45/jump_off_s*.txt" --b "$L/ml45/mu_s*.txt" > $L/ml45_jump.txt 2>&1
  $MW scripts/seeds_gate_mw.py --a "$L/ml45/brake_off_s*.txt" --b "$L/ml45/mu_s*.txt" > $L/ml45_brake.txt 2>&1
  if [ $CFG = D ]; then
    $MW scripts/seeds_gate_mw.py --a "$L/ml45/relate_lesion_s*.txt" --b "$L/ml45/mu_s*.txt" > $L/ml45_structure_mapping.txt 2>&1
    $MW scripts/seeds_gate_mw.py --a "$L/ml45/own_s*.txt" --b "$L/ml45/mu_s*.txt" > $L/ml45_parents_pointing.txt 2>&1
  fi
  mark final
fi
mark MW
