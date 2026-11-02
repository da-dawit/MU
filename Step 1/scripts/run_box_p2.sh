#!/usr/bin/env bash
# OBS 5.278 (diagnosis) and 5.279 on box F, from "Step 1":
#   (1) the felt-weight probe (probe_cw_hold.py --trace; results/cw5_probe_hold/probe_hold_felt.json);
#   (2) every task practises itself with ADR-E84's body: each P life (results/cw5_gut/lives/P_s*) practises picking,
#       pushing, pick_and_place and stacking2 into results/cw5_practice_v2; then P_v2 (tag PV2) is tested on all four
#       (results/cw5_practised_v2), development worlds, five lives.
# Env: CWPY, CHAINS (tests at once, default 5), PRACTICE_W (default 32), NO_WB=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxp2; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
OUTS="results/cw5_practice_v2 results/cw5_practised_v2 results/cw5_probe_hold"
mkdir -p $OUTS results/cw5_practice_v2/lives results/cw5_practice_v2/models
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxp2 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxp2 --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 MU_LIFT_GUIDE=1"
CH=${CHAINS:-5}; W=${PRACTICE_W:-32}
log "started: the felt-weight probe; every task practises itself (ADR-E84's body)"
( env MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 CW_PY=$CWPY \
    $PY scripts/probe_cw_hold.py --hand results/cw5_gut/models/s0/hand.pt --out results/cw5_probe_hold \
    --masses=0.02,0.03,0.045,0.06,0.075,0.09,0.1 --depths=0.0075 --heights=0.15 --fingers=2 --rates=0.005 --reps 4 --W 28 \
    --persist --trace --tag _felt > $C/logs/probe_felt.txt 2>&1 && log "felt-weight probe done" || log "felt-weight probe FAILED" ) &
for s in 0 1 2 3 4; do
  ln -sfn "$(pwd)/results/cw5_gut/models/s$s" results/cw5_practice_v2/models/s$s
  ( env $BODY CW_PY=$CWPY $PY scripts/cw_practice5.py --life results/cw5_gut/lives/P_s$s \
        --model results/cw5_gut/models/s$s/objworld.pt --hand results/cw5_gut/models/s$s/hand.pt \
        --out results/cw5_practice_v2/lives/P_s$s --seed $s --tasks picking,pushing,pick_and_place,stacking2 \
        --W $W --rounds 12 --master 0.95 --H 150 > $C/logs/practice_v2_s$s.log 2>&1 && log "practice v2 s$s done" \
        || log "practice v2 s$s FAILED" ) &
  sleep 15
done
while [ "$(grep -c 'practice v2 s[0-9] \(done\|FAILED\)' $C/logs/queue.log)" -lt 5 ]; do sleep 60; done
CWPY=$CWPY TURN=0 GDIR=results/cw5_practice_v2 LIFE=P ARM_ENV="$BODY" TEST_ARGS="--H 150" \
  TASKS="picking pushing pick_and_place stacking2" TAG=PV2 OUTD=cw5_practised_v2 CHAINS=$CH bash scripts/run_cw_turn_test.sh
log "P_v2 done"; wait; log "all done"; touch $C/done
