#!/usr/bin/env bash
# The gated second run of ML45's test tasks with the first box run's models (OBS 5.173), on the same box, from "Step 1".
# The models trained here today read structure worse (11-31% vs 50%) and fail the gate; the first run's (35 training
# tasks, never a test task) pass it on the Mac (0.58 with this box's mind). Checked again here before the test is run.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python; MW=/tmp/mw312/bin/python; GATE=${GATE:-0.55}
R=results; L0=$R/mw_v3; L=$R/mw_v3d; M=$L/run1_models
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/mw_v3d_queue.log; }
mark() { touch "$R/mw_v3d_stage_$1.done"; log "stage $1 done"; }
( $PY scripts/wb_stream.py --name mw_v3d --until $R/mw_v3d_stage_MW.done $L $R/mw_v3d_queue.log > $R/wb_stream_mw_v3d.txt 2>&1 & )
$MW scripts/dev_eval_mw.py --train dev --goals 10 --workers 32 --mind $L0/mind_dev.pkl --models $M --out $L/dev_mu.txt > $L/dev_mu.log 2>&1 || log "devcheck FAILED"
SCORE=$(grep "^== dev-test" $L/dev_mu.txt | sed -E 's/.*= ([0-9.]+) .*/\1/'); log "devcheck: ${SCORE:-none} (gate $GATE)"
if [ -n "$SCORE" ] && awk "BEGIN { exit !($SCORE >= $GATE) }"; then
  T=$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML45_V3['test']))"); log "final (second run): $T"
  $MW scripts/dev_eval_mw.py --tasks $T --goals 10 --workers 16 --mind $L0/mind_all.pkl --models $M --out $L/final_mu.txt > $L/final_mu.log 2>&1 & F1=$!
  MU_LESION=gut $MW scripts/dev_eval_mw.py --tasks $T --goals 10 --workers 16 --mind $L0/mind_all.pkl --models $M --out $L/final_lesion.txt > $L/final_lesion.log 2>&1 & F2=$!
  wait $F1 $F2; mark final
else
  log "below the gate: no second run of the test tasks"
fi
mark MW
