#!/usr/bin/env bash
# OBS 5.244's addendum on the same box, from "Step 1" (launch_box_d2.sh stages the baselines and starts it): waits for
# P_reflex's development tests (run_box_d.sh), computes gate R as pre-registered (report_box_d.py --gate), and only if
# it holds measures the declared headline on the lockbox's worlds 150-199 (never touched), 50 worlds a protocol, five
# lives: P_reflex_nudge (tag PRNL, results/cw5_lock_reflex_nudge) and, for the pairing, P_nudge (tag PNL2,
# results/cw5_lock_nudge2).
# Env: PY, CWPY, CHAINS (tests at once per arm, default 5), NO_WB=1 (no W&B stream).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxd2; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
log "waiting for P_reflex's development tests"
while [ ! -f results/cw5_reflex/done ]; do sleep 30; done
$PY scripts/report_box_d.py results --gate > $C/logs/gate.txt 2>&1; rc=$?
if [ $rc != 0 ]; then log "gate R does not hold (rc $rc): no lockbox measurement"; log "all done"; touch $C/done; exit 0; fi
log "gate R holds: the declared headline on the lockbox's worlds 150-199"
OUTS="results/cw5_lock_reflex_nudge results/cw5_lock_nudge2"; mkdir -p $OUTS
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxd2 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxd2 --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
CH=${CHAINS:-5}
for a in "MU_GRIP_REFLEX=1 MU_PLACE=1 MU_NUDGE=0.25:PRNL:cw5_lock_reflex_nudge" "MU_PLACE=1 MU_NUDGE=0.25:PNL2:cw5_lock_nudge2"; do
  env_=${a%%:*}; rest=${a#*:}; tag=${rest%%:*}; out=${rest#*:}
  ( CWPY=$CWPY TURN=0 ARM_ENV="CW_LOCK_FROM=150 $env_" TEST_ARGS="--lockbox" FINAL=50 TAG=$tag OUTD=$out CHAINS=$CH \
      bash scripts/run_cw_turn_test.sh; log "lockbox $tag done" ) &
done
wait
log "all done"; touch $C/done
