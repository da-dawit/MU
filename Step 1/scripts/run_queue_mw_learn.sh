#!/usr/bin/env bash
# MU's own learned models on the Sawyer, in place of the simulator (ADR-E64). On the box, from "Step 1"; started by
# scripts/launch_mw_learn.sh. Stages (each marked results/mw_stage_<name>.done; one W&B stream for all):
#   setup    a Meta-World venv (metaworld 3.1.1, its MuJoCo 3.3.0) that sees the box's torch
#   collect  play, then practice with the goal hidden, in the 35 dev-train scenes, every step recorded (collect_mw.py)
#   train    the world and hand models (cw_objworld, reused: train_objworld5.py, train_hand5.py), on the GPU
#   q12      how well they predict in never-played scenes; imagined structure against the simulator's (eval_mw_learned)
#   dev      the development split, goal hidden, seeing through the learned models; and through the simulator, from
#            the same mind, for the comparison
# At most four heavy processes.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python; MW=/tmp/mw312/bin/python
R=results; L=$R/mw_learn; D=$L/data; mkdir -p $D
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/mw_queue.log; }
mark() { touch "$R/mw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/tmp/mw312/bin/python scripts/(collect_mw|eval_mw_learned)\.py|^/venv/main/bin/python scripts/train_(objworld5|hand5)\.py'; }
slot() { sleep 20; while [ "$(heavy)" -ge 4 ]; do sleep 15; done; }
if [ ! -x $MW ]; then
  { command -v uv >/dev/null || pip install -q uv
    uv venv -q -p $PY --system-site-packages /tmp/mw312
    uv pip install -q --python $MW metaworld==3.1.1 packaging; } >> $R/mw_setup.log 2>&1
fi
$MW -c "import metaworld, mujoco, torch; print('metaworld ok, mujoco', mujoco.__version__, 'torch', torch.__version__)" \
    >> $R/mw_setup.log 2>&1 || { log "setup FAILED (see mw_setup.log)"; mark MW; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/mw_setup.log 2>&1
( $PY scripts/wb_stream.py --name mw_learn --until $R/mw_stage_MW.done $L $R/mw_queue.log > $R/wb_stream_mw.txt 2>&1 & )
mark setup
DEVTRAIN=$($MW -c "import metaworld.env_dict as E; t=[x for x in E.ML45_V3['train'] if x not in ['assembly-v3','button-press-v3','button-press-wall-v3','disassemble-v3','faucet-open-v3','hammer-v3','handle-pull-side-v3','pick-out-of-hole-v3','pick-place-wall-v3','stick-push-v3']]; print(','.join(t))")
log "collect: play and practice in $(echo $DEVTRAIN | tr ',' '\n' | wc -l) dev-train scenes"
[ -f $D/mind.pkl ] || $MW scripts/collect_mw.py --tasks $DEVTRAIN --out $D --practice 10 > $L/collect.txt 2>&1 \
    || log "collect FAILED"
mark collect
TASKS=$(ls $D/*.npz | xargs -n1 basename | sed 's/\.npz$//' | paste -sd, -)
log "train: world and hand models on $(ls $D/*.npz | wc -l) task files"
( $PY scripts/train_objworld5.py --data $D --tasks $TASKS --out $L/objworld.pt --steps 20000 > $L/train_objworld.txt 2>&1 \
    || log "train objworld FAILED" ) &
( $PY scripts/train_hand5.py --data $D --tasks $TASKS --out $L/hand.pt --steps 20000 > $L/train_hand.txt 2>&1 \
    || log "train hand FAILED" ) &
wait
[ -f $L/objworld.pt ] && [ -f $L/hand.pt ] || { log "train: no models; stopping"; mark MW; exit 1; }
mark train
$MW scripts/eval_mw_learned.py --models $L --part predict,probe --out $L > $L/eval_q12.txt 2>&1 || log "q12 FAILED"
mark q12
DEVTEST="assembly-v3 button-press-v3 button-press-wall-v3 disassemble-v3 faucet-open-v3 hammer-v3 handle-pull-side-v3 pick-out-of-hole-v3 pick-place-wall-v3 stick-push-v3"
for part in dev dev_oracle; do
  for t in $DEVTEST; do
    slot; ( $MW scripts/eval_mw_learned.py --models $L --mind $D/mind.pkl --part $part --tasks $t --out $L \
              > $L/eval_${part}_$t.txt 2>&1 || log "$part $t FAILED" ) &
  done
done
sleep 60; while [ "$(pgrep -fc '^/tmp/mw312/bin/python scripts/eval_mw_learned.py')" -gt 0 ]; do sleep 30; done
mark dev
mark MW
