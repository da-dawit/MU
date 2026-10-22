#!/usr/bin/env bash
# The seeds battery (OBS 5.183, ADR-E72): every arm on five lives of its own, the honest pipeline (MU sees, no simulator
# at test time), the development split at 20 goals per task, then ML45's test tasks through a gate fixed in advance.
# On the box, from "Step 1"; started by launch_mw_seeds.sh. Only results and minds come back.
#   setup   a Meta-World 3.1.1 venv on /venv/main's torch; one W&B stream for the whole queue
#   build   all lives at once (play and practice; a life's seeds: play 1000+100s, practice 2000+100s):
#           base (insight on), jump (MU_JUMP=1: it practises jumping too), gut, analogy, noplay, nopractice in the 35
#           dev-train tasks; child, child_show, child_full (2 practice episodes, play 3000+100s, practice 4000+100s;
#           the parent is base life 0, showing only or also sharing its felt instances); all45_base, all45_jump in all
#           45 training tasks (for ML45's test)
#   dev     each arm's lives on the development split (10 never-played tasks x 20 goals), and on base's lives
#           insight_off, doubt_off; on jump's lives jump_nomem (jumps in a fixed order)
#   gate    jump against base, pooled over lives and goals: kept only if the 95% CI is above zero
#   final   ML45's five test tasks x 10 goals on the five all45 lives of the kept configuration: MU, insight off,
#           and (if the jump was kept) the jump off
# Rehearsal overrides: SEEDS, GOALS, WORKERS, JOBS, BUILD_TASKS, DEV_TASKS, FINAL_TASKS, PRACTICE_EPISODES, FINAL, NO_WB,
# PY, MW.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}
SEEDS=${SEEDS:-"0 1 2 3 4"}; GOALS=${GOALS:-20}; W=${WORKERS:-16}; J=${JOBS:-8}; PE=${PRACTICE_EPISODES:-10}
R=results; L=$R/mw_seeds; M=$R/box_mw/mw_learn; mkdir -p $L/minds $L/dev $L/ml45 $L/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/mws_queue.log; }
mark() { touch "$R/mws_stage_$1.done"; log "stage $1 done"; }
pool() {    # run the commands of file $1, $J at once (bash 3.2 and 5 alike)
  while IFS= read -r cmd; do
    while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do sleep 2; done
    bash -c "$cmd" &
  done < "$1"
  wait
}
if [ ! -x "$MW" ]; then
  { command -v uv >/dev/null || pip install -q uv
    uv venv -q -p $PY --system-site-packages /tmp/mw312
    uv pip install -q --python $MW metaworld==3.1.1 packaging; } >> $R/mws_setup.log 2>&1
fi
$MW -c "import metaworld, mujoco, torch" >> $R/mws_setup.log 2>&1 || { log "setup FAILED"; mark MW; exit 1; }
[ -f $M/objworld.pt ] && [ -f $M/hand.pt ] || { log "models missing in $M"; mark MW; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/mws_setup.log 2>&1
[ "${NO_WB:-0}" = 1 ] || ( $PY scripts/wb_stream.py --name mw_seeds --until $R/mws_stage_MW.done $L $R/mws_queue.log > $R/wb_stream_mws.txt 2>&1 & )
mark setup
B=${BUILD_TASKS:+--train-tasks $BUILD_TASKS}; DT=${DEV_TASKS:+--tasks $DEV_TASKS}

# ---- build: every life at once
build() {   # name seed train envs...
  local name=$1 s=$2 train=$3; shift 3
  env "$@" MU_PLAY_SEED=$((${BASE_PLAY:-1000} + 100 * s)) MU_PRACTICE_SEED=$((${BASE_PRACTICE:-2000} + 100 * s)) \
      MU_PRACTICE_EPISODES=${EP:-$PE} \
      $MW scripts/dev_eval_mw.py --train $train $B --build-only --mind $L/minds/${name}_s$s.pkl \
      --out $L/logs/build_${name}_s$s.txt > $L/logs/build_${name}_s$s.log 2>&1 || log "build $name s$s FAILED"
  touch $L/minds/${name}_s$s.done
}
log "build: $(echo $SEEDS | wc -w) lives per arm"
for s in $SEEDS; do
  build base $s dev X=1 &
  build jump $s dev MU_JUMP=1 &
  build gut $s dev MU_LESION=gut &
  build analogy $s dev MU_LESION=analogy &
  build noplay $s dev MU_NO_PLAY=1 &
  build nopractice $s dev MU_NO_PRACTICE=1 &
  build all45_base $s all X=1 &
  build all45_jump $s all MU_JUMP=1 &
  ( BASE_PLAY=3000 BASE_PRACTICE=4000 EP=2 build child $s dev X=1 ) &
  ( while [ ! -f $L/minds/base_s0.done ]; do sleep 20; done       # the parent: base's first life, grown
    BASE_PLAY=3000 BASE_PRACTICE=4000 EP=2 build child_show $s dev MU_PARENT=$L/minds/base_s0.pkl MU_PARENT_REFER=0
    BASE_PLAY=3000 BASE_PRACTICE=4000 EP=2 build child_full $s dev MU_PARENT=$L/minds/base_s0.pkl MU_PARENT_REFER=1 ) &
done
wait
log "built: $(ls $L/minds/*.pkl 2>/dev/null | wc -l) minds"
mark build

# ---- dev: every arm's lives, JOBS at once, each with WORKERS workers
JOBSF=$L/dev_jobs.txt; : > $JOBSF
job() {   # out mind envs...
  local out=$1 mind=$2; shift 2
  [ -f $L/minds/$mind.pkl ] || { log "no mind $mind for $out"; return; }
  echo "env $* $MW scripts/dev_eval_mw.py $DT --goals $GOALS --workers $W --mind $L/minds/$mind.pkl --models $M --out $L/dev/$out.txt > $L/logs/dev_$out.log 2>&1 || echo \$(date -u +%H:%M:%S) dev $out FAILED >> $R/mws_queue.log" >> $JOBSF
}
for s in $SEEDS; do
  job base_s$s base_s$s X=1;              job jump_s$s jump_s$s MU_JUMP=1
  job gut_s$s gut_s$s MU_LESION=gut;      job analogy_s$s analogy_s$s MU_LESION=analogy
  job noplay_s$s noplay_s$s X=1;          job nopractice_s$s nopractice_s$s X=1
  job insight_off_s$s base_s$s MU_INSIGHT=0;  job doubt_off_s$s base_s$s MU_INSIGHT_DOUBT=0
  job jump_nomem_s$s jump_s$s MU_JUMP=1 MU_JUMP_MEMORY=0
  job child_s$s child_s$s X=1;            job child_show_s$s child_show_s$s X=1
  job child_full_s$s child_full_s$s X=1
done
log "dev: $(wc -l < $JOBSF) runs, $J at once"
pool $JOBSF
mark dev

# ---- gate (fixed in advance): the jump stays only if pooled over lives and goals its CI is above zero
if $MW scripts/seeds_gate_mw.py --a "$L/dev/base_s*.txt" --b "$L/dev/jump_s*.txt" --gate > $L/gate_jump.txt 2>&1; then
  FINALCFG=jump; log "gate: the jump is kept ($(tail -1 $L/gate_jump.txt))"
else
  FINALCFG=base; log "gate: the jump is not kept ($(tail -1 $L/gate_jump.txt))"
fi
for arm in gut analogy noplay nopractice insight_off doubt_off; do
  $MW scripts/seeds_gate_mw.py --a "$L/dev/${arm}_s*.txt" --b "$L/dev/base_s*.txt" > $L/what_${arm}_buys.txt 2>&1
done
$MW scripts/seeds_gate_mw.py --a "$L/dev/jump_nomem_s*.txt" --b "$L/dev/jump_s*.txt" > $L/what_jump_memory_buys.txt 2>&1
$MW scripts/seeds_gate_mw.py --a "$L/dev/child_s*.txt" --b "$L/dev/child_show_s*.txt" > $L/what_parent_show_buys.txt 2>&1
$MW scripts/seeds_gate_mw.py --a "$L/dev/child_s*.txt" --b "$L/dev/child_full_s*.txt" > $L/what_parent_full_buys.txt 2>&1
echo $FINALCFG > $L/final_config.txt
mark gate

# ---- final: ML45's test tasks on the kept configuration's five lives
if [ "${FINAL:-1}" = 1 ]; then
  T=${FINAL_TASKS:-$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML45_V3['test']))")}
  log "final ($FINALCFG): $T"
  FJ=$L/final_jobs.txt; : > $FJ
  JE=$([ $FINALCFG = jump ] && echo MU_JUMP=1 || echo X=1)
  for s in $SEEDS; do
    m=all45_${FINALCFG}_s$s; [ -f $L/minds/$m.pkl ] || { log "no mind $m"; continue; }
    echo "env $JE $MW scripts/dev_eval_mw.py --tasks $T --goals 10 --workers $W --mind $L/minds/$m.pkl --models $M --out $L/ml45/mu_s$s.txt > $L/logs/ml45_mu_s$s.log 2>&1" >> $FJ
    echo "env $JE MU_INSIGHT=0 $MW scripts/dev_eval_mw.py --tasks $T --goals 10 --workers $W --mind $L/minds/$m.pkl --models $M --out $L/ml45/insight_off_s$s.txt > $L/logs/ml45_insight_off_s$s.log 2>&1" >> $FJ
    [ $FINALCFG = jump ] && echo "env X=1 $MW scripts/dev_eval_mw.py --tasks $T --goals 10 --workers $W --mind $L/minds/$m.pkl --models $M --out $L/ml45/jump_off_s$s.txt > $L/logs/ml45_jump_off_s$s.log 2>&1" >> $FJ
  done
  pool $FJ
  $MW scripts/seeds_gate_mw.py --a "$L/ml45/insight_off_s*.txt" --b "$L/ml45/mu_s*.txt" > $L/ml45_insight.txt 2>&1
  [ $FINALCFG = jump ] && $MW scripts/seeds_gate_mw.py --a "$L/ml45/jump_off_s*.txt" --b "$L/ml45/mu_s*.txt" > $L/ml45_jump.txt 2>&1
  mark final
fi
mark MW
