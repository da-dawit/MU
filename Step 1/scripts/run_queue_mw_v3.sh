#!/usr/bin/env bash
# MU on ML45 with nothing from the simulator at test time (ADR-E69). On the box, from "Step 1"; started by
# launch_mw_v3.sh. Everything is made on the box (the link to it may be slow): only results, minds and models come back.
#   setup     a Meta-World 3.1.1 venv on /venv/main's torch; one W&B stream for the whole queue
#   collect   play and practice in all 45 training tasks, 9 groups at once: data for MU's world and hand models
#   build     meanwhile, play and practice in order: the 35 dev-train tasks (mind_dev) and all 45 (mind_all)
#   train     world and hand models (GPU): a dev pair on the 35 dev-train tasks, an all pair on all 45
#   devcheck  the development split (10 tasks x 10 goals, goal hidden) by the honest pipeline (OBS 5.172) through the
#             dev pair: MU, then MU with its gut lesioned, from the same practised mind
#   final     only with FINAL=1, once: ML45's five test tasks, 10 goals each: MU through the all pair, MU with its gut
#             lesioned, and MU with the simulator's help (the privileged reference)
# Rehearsal overrides: COLLECT_GROUPS, DEV_TASKS, BUILD_TASKS, FINAL_TASKS, GOALS, WORKERS, STEPS, NO_WB, PY, MW.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}
W=${WORKERS:-16}; GOALS=${GOALS:-10}; STEPS=${STEPS:-20000}
R=results; L=$R/mw_v3; D=$L/data; mkdir -p $D $L/all $L/dev_models
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/mw3_queue.log; }
mark() { touch "$R/mw3_stage_$1.done"; log "stage $1 done"; }
if [ ! -x "$MW" ]; then
  { command -v uv >/dev/null || pip install -q uv
    uv venv -q -p $PY --system-site-packages /tmp/mw312
    uv pip install -q --python $MW metaworld==3.1.1 packaging; } >> $R/mw3_setup.log 2>&1
fi
$MW -c "import metaworld, mujoco, torch" >> $R/mw3_setup.log 2>&1 || { log "setup FAILED"; mark MW; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/mw3_setup.log 2>&1
[ "${NO_WB:-0}" = 1 ] || ( $PY scripts/wb_stream.py --name mw_v3 --until $R/mw3_stage_MW.done $L $R/mw3_queue.log > $R/wb_stream_mw3.txt 2>&1 & )
mark setup
DEVTEST="assembly-v3,button-press-v3,button-press-wall-v3,disassemble-v3,faucet-open-v3,hammer-v3,handle-pull-side-v3,pick-out-of-hole-v3,pick-place-wall-v3,stick-push-v3"
TGROUPS=${COLLECT_GROUPS:-$($MW - <<'PY'
import metaworld.env_dict as E
dev_test = ['assembly-v3','button-press-v3','button-press-wall-v3','disassemble-v3','faucet-open-v3','hammer-v3',
            'handle-pull-side-v3','pick-out-of-hole-v3','pick-place-wall-v3','stick-push-v3']
tr = [t for t in E.ML45_V3['train'] if t not in dev_test]
print(" ".join(",".join(g) for g in [tr[i:i + 5] for i in range(0, len(tr), 5)] + [dev_test[:5], dev_test[5:]]))
PY
)}
B=${BUILD_TASKS:+--train-tasks $BUILD_TASKS}
log "collect: $(echo $TGROUPS | wc -w) groups, all at once"
g=0
for grp in $TGROUPS; do
  ( $MW scripts/collect_mw.py --tasks $grp --out $D --practice 10 --mind-out mind_g$g.pkl > $L/collect_g$g.txt 2>&1 \
      || log "collect group $g FAILED"; touch $L/g$g.done ) &
  g=$((g + 1))
done
NG=$g
( $MW scripts/dev_eval_mw.py --train dev $B --build-only --mind $L/mind_dev.pkl --out $L/build_dev.txt > $L/build_dev.log 2>&1 || log "build dev FAILED"; mark build_dev ) &
( $MW scripts/dev_eval_mw.py --train all $B --build-only --mind $L/mind_all.pkl --out $L/build_all.txt > $L/build_all.log 2>&1 || log "build FAILED"; mark build ) &
for i in $(seq 0 $((NG - 1))); do while [ ! -f $L/g$i.done ]; do sleep 15; done; done; mark collect
ALL=$(ls $D/*.npz | xargs -n1 basename | sed 's/\.npz$//' | paste -sd, -)
DEVTRAIN=$(ls $D/*.npz | xargs -n1 basename | sed 's/\.npz$//' | grep -v -E "^($(echo $DEVTEST | sed 's/,/|/g'))__" | paste -sd, -)
log "train: dev pair on $(echo $DEVTRAIN | tr ',' '\n' | wc -l) files, all pair on $(echo $ALL | tr ',' '\n' | wc -l)"
$PY scripts/train_objworld_mw.py --data $D --tasks $DEVTRAIN --out $L/dev_models/objworld.pt --steps $STEPS > $L/dev_models/train_objworld.txt 2>&1 & P3=$!
$PY scripts/train_hand5.py --data $D --tasks $DEVTRAIN --out $L/dev_models/hand.pt --steps $STEPS > $L/dev_models/train_hand.txt 2>&1 & P4=$!
$PY scripts/train_objworld_mw.py --data $D --tasks $ALL --out $L/all/objworld.pt --steps $STEPS > $L/all/train_objworld.txt 2>&1 & P1=$!
$PY scripts/train_hand5.py --data $D --tasks $ALL --out $L/all/hand.pt --steps $STEPS > $L/all/train_hand.txt 2>&1 & P2=$!
wait $P1 $P2 $P3 $P4
[ -f $L/all/objworld.pt ] && [ -f $L/all/hand.pt ] && [ -f $L/dev_models/objworld.pt ] && [ -f $L/dev_models/hand.pt ] \
  || { log "train: models missing; stopping"; mark MW; exit 1; }
mark train
DT=${DEV_TASKS:+--tasks $DEV_TASKS}
( while [ ! -f $R/mw3_stage_build_dev.done ]; do sleep 15; done
  $MW scripts/dev_eval_mw.py --train dev $B $DT --goals $GOALS --workers $W --mind $L/mind_dev.pkl --models $L/dev_models --out $L/dev_mu.txt > $L/dev_mu.log 2>&1 || log "devcheck MU FAILED"
  MU_LESION=gut $MW scripts/dev_eval_mw.py --train dev $B $DT --goals $GOALS --workers $W --mind $L/mind_dev.pkl --models $L/dev_models --out $L/dev_lesion.txt > $L/dev_lesion.log 2>&1 || log "devcheck lesion FAILED"
  mark devcheck ) &
while [ ! -f $R/mw3_stage_build.done ]; do sleep 15; done
if [ "${FINAL:-0}" = 1 ]; then
  T=${FINAL_TASKS:-$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML45_V3['test']))")}
  log "final: $T"
  $MW scripts/dev_eval_mw.py --tasks $T --goals $GOALS --workers $W --mind $L/mind_all.pkl --models $L/all --out $L/final_mu.txt > $L/final_mu.log 2>&1 & F1=$!
  MU_LESION=gut $MW scripts/dev_eval_mw.py --tasks $T --goals $GOALS --workers $W --mind $L/mind_all.pkl --models $L/all --out $L/final_lesion.txt > $L/final_lesion.log 2>&1 & F2=$!
  MU_END=sim MU_REAL_EXPERIMENT=1 $MW scripts/dev_eval_mw.py --tasks $T --goals $GOALS --workers $W --mind $L/mind_all.pkl --out $L/final_sim.txt > $L/final_sim.log 2>&1 & F3=$!
  wait $F1 $F2 $F3
  mark final
fi
while [ ! -f $R/mw3_stage_devcheck.done ]; do sleep 15; done
mark MW
