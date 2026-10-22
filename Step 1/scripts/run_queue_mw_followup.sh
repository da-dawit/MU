#!/usr/bin/env bash
# A follow-up on the seeds battery's box (OBS 5.184), from "Step 1": the jump with end regret (MU_JUMP_REGRET=1: jumps
# that brought nothing are undone before evaluation) on the jump arm's five lives; and base lives 0 and 1 through each of
# the five new model pairs (results/mw_models/s1..s5: how much MU depends on its learned models).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}; W=${WORKERS:-16}; J=${JOBS:-8}; GOALS=${GOALS:-20}
R=results; L=$R/mw_seeds; mkdir -p $L/followup $L/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/mwf_queue.log; }
pool() {
  while IFS= read -r cmd; do
    while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do sleep 2; done
    bash -c "$cmd" &
  done < "$1"
  wait
}
[ "${NO_WB:-0}" = 1 ] || ( $PY scripts/wb_stream.py --name mw_followup --until $R/mwf_stage_MW.done $L/followup $R/mwf_queue.log > $R/wb_stream_mwf.txt 2>&1 & )
F=$L/followup_jobs.txt; : > $F
for s in 0 1 2 3 4; do
  echo "env MU_JUMP=1 MU_JUMP_REGRET=1 $MW scripts/dev_eval_mw.py --goals $GOALS --workers $W --mind $L/minds/jump_s$s.pkl --models $R/box_mw/mw_learn --out $L/followup/jump_regret_s$s.txt > $L/logs/fu_jump_regret_s$s.log 2>&1" >> $F
done
for b in 0 1; do
  for m in s1 s2 s3 s4 s5; do
    echo "env X=1 $MW scripts/dev_eval_mw.py --goals $GOALS --workers $W --mind $L/minds/base_s$b.pkl --models $R/mw_models/$m --out $L/followup/base_s${b}_models_$m.txt > $L/logs/fu_base_s${b}_models_$m.log 2>&1" >> $F
  done
done
log "followup: $(wc -l < $F) runs, $J at once"
pool $F
log "followup done"; touch $R/mwf_stage_MW.done
