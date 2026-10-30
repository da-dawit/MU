#!/usr/bin/env bash
# OBS 5.246's addendum on box C, from "Step 1": waits for P_ease's development tests (run_box_c3.sh) and P_reflex_nudge's
# (box D), computes gate E as pre-registered (report_box_d.py results --gate-e), and only if it holds measures the
# declared headline with the ease on the lockbox's worlds 200-249 (never touched), 50 worlds a protocol, five lives:
# P_ease (tag PEL, results/cw5_lock_ease) and, for the pairing, P_reflex_nudge (tag PRNL2, results/cw5_lock_reflex_nudge2).
# Env: PY, CWPY, CHAINS (tests at once per arm, default 5), NO_WB=1 (no W&B stream).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxc4; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
log "waiting for P_ease's development tests"
while [ ! -f results/cw5_ease/done ] || [ ! -f results/cw5_reflex_nudge/done ]; do sleep 30; done
$PY scripts/report_box_d.py results --gate-e > $C/logs/gate.txt 2>&1; rc=$?
if [ $rc != 0 ]; then log "gate E does not hold (rc $rc): no lockbox measurement"; log "all done"; touch $C/done; exit 0; fi
log "gate E holds: the declared headline with the ease on the lockbox's worlds 200-249"
OUTS="results/cw5_lock_ease results/cw5_lock_reflex_nudge2"; mkdir -p $OUTS
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxc4 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxc4 --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
CH=${CHAINS:-5}
for a in "MU_GRIP_EASE=1 MU_GRIP_REFLEX=1 MU_PLACE=1 MU_NUDGE=0.25:PEL:cw5_lock_ease" \
         "MU_GRIP_REFLEX=1 MU_PLACE=1 MU_NUDGE=0.25:PRNL2:cw5_lock_reflex_nudge2"; do
  env_=${a%%:*}; rest=${a#*:}; tag=${rest%%:*}; out=${rest#*:}
  ( CWPY=$CWPY TURN=0 ARM_ENV="CW_LOCK_FROM=200 $env_" TEST_ARGS="--lockbox" FINAL=50 TAG=$tag OUTD=$out CHAINS=$CH \
      bash scripts/run_cw_turn_test.sh; log "lockbox $tag done" ) &
done
wait
log "all done"; touch $C/done
