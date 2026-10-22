#!/usr/bin/env bash
# MU's learned world and hand models, more of them, on the GPU while the CPU runs the seeds battery (2026-10-22): model
# seeds 1-5 at the first box run's recipe (20k steps, the same data: results/box_mw/mw_learn/data, the 35 dev-train
# tasks), and seeds 1-2 trained three times longer; then each pair's reading of the ten never-played scenes
# (eval_mw_learned.py predict, probe), against the first run's pair. For lives that each see through their own models
# (the paper's model variance), and to learn whether longer training reads structure better.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}
D=results/box_mw/mw_learn/data; O=results/mw_models; mkdir -p $O
TASKS=$(ls $D/*.npz | xargs -n1 basename | sed 's/\.npz$//' | paste -sd, -)
log() { echo "$(date -u +%H:%M:%S) $*" >> results/mwg_queue.log; }
train() {   # name seed steps
  mkdir -p $O/$1
  $PY scripts/train_objworld_mw.py --data $D --tasks $TASKS --out $O/$1/objworld.pt --steps $3 --seed $2 > $O/$1/train_objworld.txt 2>&1 &
  $PY scripts/train_hand5.py --data $D --tasks $TASKS --out $O/$1/hand.pt --steps $3 --seed $2 > $O/$1/train_hand.txt 2>&1 &
}
log "train: model seeds 1-5 (20k steps) and 1-2 (60k), $(echo $TASKS | tr ',' '\n' | wc -l) data files"
for s in 1 2 3 4 5; do train s$s $s 20000; done
for s in 1 2; do train long_s$s $s 60000; done
wait
log "trained: $(ls $O/*/objworld.pt 2>/dev/null | wc -l) world models, $(ls $O/*/hand.pt 2>/dev/null | wc -l) hand models"
for m in $O/*/; do
  [ -f $m/objworld.pt ] && [ -f $m/hand.pt ] || continue
  $MW scripts/eval_mw_learned.py --models $m --mind results/box_mw/mw_learn/mind.pkl --part predict,probe --out $m > $m/eval.txt 2>&1 &
done
wait
log "evaluated"; touch results/mwg_stage_done.done
