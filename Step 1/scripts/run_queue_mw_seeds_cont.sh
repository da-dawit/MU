#!/usr/bin/env bash
# run_queue_mw_seeds.sh from its dev stage on (2026-10-22): the builds run on, and each development run starts as soon as
# its life is built, so the threads the single-process builds leave idle are used (the first queue waited for every
# life). Then the gate and ML45's test exactly as in run_queue_mw_seeds.sh (OBS 5.183, ADR-E72).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -f ~/.wandb_env ] && . ~/.wandb_env
MW=${MW:-/tmp/mw312/bin/python}
SEEDS=${SEEDS:-"0 1 2 3 4"}; GOALS=${GOALS:-20}; W=${WORKERS:-16}; J=${JOBS:-8}; JB=${JOBS_BUILDING:-6}
R=results; L=$R/mw_seeds; M=$R/box_mw/mw_learn
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/mws_queue.log; }
mark() { touch "$R/mws_stage_$1.done"; log "stage $1 done"; }
DT=${DEV_TASKS:+--tasks $DEV_TASKS}
JOBSF=$L/dev_jobs.txt; : > $JOBSF
job() {   # out mind envs...
  local out=$1 mind=$2; shift 2
  echo "$mind|env $* $MW scripts/dev_eval_mw.py $DT --goals $GOALS --workers $W --mind $L/minds/$mind.pkl --models $M --out $L/dev/$out.txt > $L/logs/dev_$out.log 2>&1 || echo \$(date -u +%H:%M:%S) dev $out FAILED >> $R/mws_queue.log" >> $JOBSF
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
slots() { if pgrep -f -- "--build-only" > /dev/null; then echo $JB; else echo $J; fi; }
state() {   # 0 built, 1 not yet, 2 failed (marked done, no mind)
  [ -f $L/minds/$1.done ] || return 1
  [ -f $L/minds/$1.pkl ] && return 0 || return 2
}
log "dev (continued): $(wc -l < $JOBSF) runs, each as soon as its life is built ($JB at once while building, then $J)"
left=$(cat $JOBSF)
while [ -n "$left" ]; do
  next=""
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    mind=${line%%|*}; cmd=${line#*|}
    state $mind; st=$?
    if [ $st = 2 ]; then log "no mind $mind: its run is dropped"; continue; fi
    if [ $st = 0 ] && [ "$(jobs -rp | wc -l)" -lt "$(slots)" ]; then
      bash -c "$cmd" &
    else
      next="$next$line"$'\n'
    fi
  done <<< "$left"
  left=$(printf "%s" "$next" | sed '/^$/d')
  [ -n "$left" ] && sleep 10
done
wait
mark dev

# ---- gate (fixed in advance, OBS 5.183): the jump stays only if pooled over lives and goals its CI is above zero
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
pool() {
  while IFS= read -r cmd; do
    while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do sleep 2; done
    bash -c "$cmd" &
  done < "$1"
  wait
}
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
