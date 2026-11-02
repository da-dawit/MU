#!/usr/bin/env bash
# OBS 5.267 and 5.268 on box F, from "Step 1" (after run_box_f.sh; the code and lives are there):
#   (1) OBS 5.267: OBS 5.233's learned-grip children (PL, results/cw5_gut2/lives/PL_s*) practise what fails as P did
#       (cw_practice5.py, ADR-E81; their body: MU_GRIP_PARTS=2 and ADR-E80's), into results/cw5_practice_pl; then
#       PL_practised (tag PLPR, results/cw5_pl_practised) against PL_far (tag PLFB, results/cw5_pl_far_b, started at once);
#   (2) OBS 5.268: P's second practice session, from its practised memory (results/cw5_practice/lives/P_s*), on fresh
#       seeds (--seed s+50: 8,500,000 + 10,000 s, never session 1's, a test's or the lockbox's), into
#       results/cw5_practice2; then P_practised2 (tag PPR2, results/cw5_practised2), paired with P_practised (PPR,
#       results/cw5_practised, run on this box).
# Env: CWPY, CHAINS (tests at once per arm, default 5), PRACTICE_W (worlds a round, default 32), NO_WB=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxf4; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
OUTS="results/cw5_practice_pl results/cw5_practice2 results/cw5_pl_far_b results/cw5_pl_practised results/cw5_practised2"
mkdir -p $OUTS results/cw5_practice_pl/lives results/cw5_practice_pl/models results/cw5_practice2/lives results/cw5_practice2/models
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxf4 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxf4 --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1"
CH=${CHAINS:-5}; W=${PRACTICE_W:-32}
log "started: PL_far; practice of PL and P's second session"
( CWPY=$CWPY TURN=0 GDIR=results/cw5_gut2 LIFE=PL ARM_ENV="MU_GRIP_PARTS=2 $BODY" TEST_ARGS="--H 150" TAG=PLFB \
    OUTD=cw5_pl_far_b CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "PL_far done" ) &
for s in 0 1 2 3 4; do
  ln -sfn "$(pwd)/results/cw5_gut2/models/s$s" results/cw5_practice_pl/models/s$s
  ln -sfn "$(pwd)/results/cw5_gut/models/s$s" results/cw5_practice2/models/s$s
  ( env MU_GRIP_PARTS=2 $BODY CW_PY=$CWPY $PY scripts/cw_practice5.py --life results/cw5_gut2/lives/PL_s$s \
        --model results/cw5_gut2/models/s$s/objworld.pt --hand results/cw5_gut2/models/s$s/hand.pt \
        --out results/cw5_practice_pl/lives/PL_s$s --seed $s --W $W --rounds 12 --master 0.95 --H 150 \
        > $C/logs/practice_pl_s$s.log 2>&1 && log "practice PL s$s done" || log "practice PL s$s FAILED" ) &
  sleep 10
  ( env $BODY CW_PY=$CWPY $PY scripts/cw_practice5.py --life results/cw5_practice/lives/P_s$s \
        --model results/cw5_gut/models/s$s/objworld.pt --hand results/cw5_gut/models/s$s/hand.pt \
        --out results/cw5_practice2/lives/P_s$s --seed $((s + 50)) --W $W --rounds 12 --master 0.95 --H 150 \
        > $C/logs/practice2_s$s.log 2>&1 && log "practice2 P s$s done" || log "practice2 P s$s FAILED" ) &
  sleep 10
done
( while [ "$(grep -c 'practice PL s[0-9] \(done\|FAILED\)' $C/logs/queue.log)" -lt 5 ]; do sleep 30; done
  CWPY=$CWPY TURN=0 GDIR=results/cw5_practice_pl LIFE=PL ARM_ENV="MU_GRIP_PARTS=2 $BODY" TEST_ARGS="--H 150" TAG=PLPR \
    OUTD=cw5_pl_practised CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "PL_practised done" ) &
( while [ "$(grep -c 'practice2 P s[0-9] \(done\|FAILED\)' $C/logs/queue.log)" -lt 5 ]; do sleep 30; done
  CWPY=$CWPY TURN=0 GDIR=results/cw5_practice2 LIFE=P ARM_ENV="$BODY" TEST_ARGS="--H 150" TAG=PPR2 \
    OUTD=cw5_practised2 CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "P_practised2 done" ) &
wait
log "all done"; touch $C/done
