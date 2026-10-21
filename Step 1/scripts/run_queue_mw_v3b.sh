#!/usr/bin/env bash
# The data fix after the third box run (OBS 5.173), on the same box, from "Step 1"; run_queue_mw_v3.sh ran first.
#   collect   all 45 training tasks again, the practice scene's experiments recorded ten more times (collect_mw.py
#             --probe-repeats): the first run had recorded them every episode, and its models learned imagination there
#   train     a dev pair and an all pair of models on that data (GPU)
#   probe     how often the dev pair's imagined structure agrees with the simulator's, in the ten never-played scenes
#   devcheck  the development split by the honest pipeline, from mind_dev of run_queue_mw_v3.sh, through the new dev pair
#   final     only if the development split is at least GATE: ML45's five test tasks again (a second run, reported
#             beside the first), MU and MU with its gut lesioned, from mind_all of run_queue_mw_v3.sh
#   TRAINER=objworld5 (with SKIP_COLLECT=1, OUT=mw_v3c): the world models as the first run trained them, every member on
#             every task (train_objworld5.py), instead of each member on its own 75% (train_objworld_mw.py, ADR-E65)
# Rehearsal overrides: COLLECT_GROUPS, DEV_TASKS, FINAL_TASKS, GOALS, WORKERS, STEPS, GATE, NO_WB, PY, MW.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}
W=${WORKERS:-32}; GOALS=${GOALS:-10}; STEPS=${STEPS:-20000}; GATE=${GATE:-0.55}
OUT=${OUT:-mw_v3b}; TRAINER=${TRAINER:-objworld_mw}
R=results; L0=$R/mw_v3; L=$R/$OUT; D=$R/mw_v3b/data; mkdir -p $D $L/all $L/dev_models
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/${OUT}_queue.log; }
mark() { touch "$R/${OUT}_stage_$1.done"; log "stage $1 done"; }
[ "${NO_WB:-0}" = 1 ] || ( $PY scripts/wb_stream.py --name $OUT --until $R/${OUT}_stage_MW.done $L $R/${OUT}_queue.log > $R/wb_stream_$OUT.txt 2>&1 & )
DEVTEST="assembly-v3,button-press-v3,button-press-wall-v3,disassemble-v3,faucet-open-v3,hammer-v3,handle-pull-side-v3,pick-out-of-hole-v3,pick-place-wall-v3,stick-push-v3"
TGROUPS=${COLLECT_GROUPS:-$($MW - <<'PY'
import metaworld.env_dict as E
dev_test = ['assembly-v3','button-press-v3','button-press-wall-v3','disassemble-v3','faucet-open-v3','hammer-v3',
            'handle-pull-side-v3','pick-out-of-hole-v3','pick-place-wall-v3','stick-push-v3']
tr = [t for t in E.ML45_V3['train'] if t not in dev_test]
print(" ".join(",".join(g) for g in [tr[i:i + 5] for i in range(0, len(tr), 5)] + [dev_test[:5], dev_test[5:]]))
PY
)}
if [ "${SKIP_COLLECT:-0}" != 1 ]; then
log "collect: $(echo $TGROUPS | wc -w) groups, experiments recorded ten more times"
g=0
for grp in $TGROUPS; do
  ( $MW scripts/collect_mw.py --tasks $grp --out $D --practice 10 --probe-repeats 10 --mind-out mind_g$g.pkl > $L/collect_g$g.txt 2>&1 \
      || log "collect group $g FAILED"; touch $L/g$g.done ) &
  g=$((g + 1))
done
for i in $(seq 0 $((g - 1))); do while [ ! -f $L/g$i.done ]; do sleep 10; done; done; mark collect
fi
ALL=$(ls $D/*.npz | xargs -n1 basename | sed 's/\.npz$//' | paste -sd, -)
DEVTRAIN=$(ls $D/*.npz | xargs -n1 basename | sed 's/\.npz$//' | grep -v -E "^($(echo $DEVTEST | sed 's/,/|/g'))__" | paste -sd, -)
log "train: dev pair on $(echo $DEVTRAIN | tr ',' '\n' | wc -l) files, all pair on $(echo $ALL | tr ',' '\n' | wc -l)"
$PY scripts/train_$TRAINER.py --data $D --tasks $DEVTRAIN --out $L/dev_models/objworld.pt --steps $STEPS > $L/dev_models/train_objworld.txt 2>&1 & P3=$!
$PY scripts/train_hand5.py --data $D --tasks $DEVTRAIN --out $L/dev_models/hand.pt --steps $STEPS > $L/dev_models/train_hand.txt 2>&1 & P4=$!
$PY scripts/train_$TRAINER.py --data $D --tasks $ALL --out $L/all/objworld.pt --steps $STEPS > $L/all/train_objworld.txt 2>&1 & P1=$!
$PY scripts/train_hand5.py --data $D --tasks $ALL --out $L/all/hand.pt --steps $STEPS > $L/all/train_hand.txt 2>&1 & P2=$!
wait $P1 $P2 $P3 $P4
[ -f $L/all/objworld.pt ] && [ -f $L/all/hand.pt ] && [ -f $L/dev_models/objworld.pt ] && [ -f $L/dev_models/hand.pt ] \
  || { log "train: models missing; stopping"; mark MW; exit 1; }
mark train
$MW scripts/eval_mw_learned.py --models $L/dev_models --part probe --tasks ${DEV_TASKS:-$DEVTEST} --seeds 3 --out $L > $L/q_probe.txt 2>&1 || log "probe FAILED"
log "probe: $(grep -i 'imagined structure' $L/q_probe.txt | tail -1 | cut -c10-)"
mark probe
DT=${DEV_TASKS:+--tasks $DEV_TASKS}
$MW scripts/dev_eval_mw.py --train dev $DT --goals $GOALS --workers $W --mind $L0/mind_dev.pkl --models $L/dev_models --out $L/dev_mu.txt > $L/dev_mu.log 2>&1 || log "devcheck FAILED"
SCORE=$(grep "^== dev-test" $L/dev_mu.txt | sed -E 's/.*= ([0-9.]+) .*/\1/'); log "devcheck: ${SCORE:-none} (gate $GATE)"
mark devcheck
if [ -n "$SCORE" ] && awk "BEGIN { exit !($SCORE >= $GATE) }"; then
  T=${FINAL_TASKS:-$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML45_V3['test']))")}
  log "final (second run): $T"
  $MW scripts/dev_eval_mw.py --tasks $T --goals $GOALS --workers $((W / 2)) --mind $L0/mind_all.pkl --models $L/all --out $L/final_mu.txt > $L/final_mu.log 2>&1 & F1=$!
  MU_LESION=gut $MW scripts/dev_eval_mw.py --tasks $T --goals $GOALS --workers $((W / 2)) --mind $L0/mind_all.pkl --models $L/all --out $L/final_lesion.txt > $L/final_lesion.log 2>&1 & F2=$!
  wait $F1 $F2
  mark final
else
  log "below the gate: no second run of the test tasks"
fi
mark MW
