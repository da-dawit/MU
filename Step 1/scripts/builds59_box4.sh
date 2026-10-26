#!/usr/bin/env bash
# Lives 5-9 of box4's generations, all at once (the same recipe and seeds as run_queue_mw_box4.sh's scarce/chain).
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
M=results/box4/minds; L=results/box4/logs; MW=/tmp/mw312/bin/python
log() { echo "$(date -u +%H:%M:%S) $*" >> results/box4_queue.log; }
scarce() {
  env MU_HONEST=1 MU_MOTOR=learned MU_POKE_INNATE=0 MU_PLAY_TRIALS=1 MU_LIFT_TRIES=2 MU_POKE_REPEATS=0 \
    MU_PLAY_SEED=$3 MU_PRACTICE_SEED=$4 MU_PRACTICE_EPISODES=10 MU_PARENT=$M/$2.pkl \
    $MW scripts/dev_eval_mw.py --train dev --build-only --mind $M/$1.pkl --out $L/build_$1.txt > $L/build_$1.log 2>&1 \
    && touch $M/$1.ok || { log "build $1 FAILED"; touch $M/$1.failed; }
}
for s in 5 6 7 8 9; do
  ( [ -f $M/G3_s$s.ok ] || scarce G3_s$s P_s$s $((5000 + 100 * s)) $((6000 + 100 * s))
    [ -f $M/G3_s$s.ok ] && { [ -f $M/G4_s$s.ok ] || scarce G4_s$s G3_s$s $((7000 + 100 * s)) $((8000 + 100 * s)); } || touch $M/G4_s$s.failed ) &
done
log "builds: G3, G4 for lives 5-9 at once"
wait
