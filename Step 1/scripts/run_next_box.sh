#!/usr/bin/env bash
# Two pieces of work beside each other on one box, from "Step 1" (launch_next_box.sh stages and starts it):
#   (a) OBS 5.238: OBS 5.219's designed-clip children (results/cw5_gut/lives/P_s*) tested with MU_PLACE=1
#       MU_NUDGE=0.25 on CausalWorld's development worlds (run_cw_turn_test.sh, tag PN, results/cw5_nudge);
#   (b) box-close, ML45's one weak task: the schema minds rebuilt as run_ml45_schema.sh made them
#       (teach_relations_mw.py --train all --goals 5 on each life's P45 mind), then every step of box-close's ten
#       goals in each of five lives traced with PJ45S's switches (trace_mw_goals.py; results/next/trace/s<life>);
#   (c) OBS 5.239: the same children tested with the felt weight held (--hold_i 0.3: results/cw5_hold, tag PH), and with
#       the twist's squeeze too (--hold_i 0.3 --tilt_grip 1: results/cw5_both, tag PB); and OBS 5.233's learned-grip
#       children (PL, MU_GRIP_PARTS=2) with the felt weight held (results/cw5_hold_pl, tag PLH).
# Env: PY, MW, CWPY, CHAINS (each arm's tests at once, default 4), TRACE_WORKERS (default 10).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}
N=results/next; mkdir -p $N/minds $N/trace $N/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $N/logs/queue.log; }
[ -x "$CWPY" ] || bash scripts/check_causalworld.sh > $N/logs/cw_setup.log 2>&1        # CausalWorld's own Python 3.8
$CWPY -c "import causal_world" >> $N/logs/cw_setup.log 2>&1 || log "CausalWorld setup FAILED"
if [ ! -x "$MW" ]; then                                                               # Meta-World 3.1.1
  { command -v uv >/dev/null || pip install -q uv
    uv venv -q -p $PY --system-site-packages /tmp/mw312
    uv pip install -q --python $MW metaworld==3.1.1 packaging; } >> $N/logs/mw_setup.log 2>&1
fi
$MW -c "import metaworld, mujoco, torch" >> $N/logs/mw_setup.log 2>&1 || log "Meta-World setup FAILED"
log "setup done"
( CWPY=$CWPY TURN=0 ARM_ENV="MU_PLACE=1 MU_NUDGE=0.25" TAG=PN OUTD=cw5_nudge CHAINS=${CHAINS:-4} \
    bash scripts/run_cw_turn_test.sh; log "the nudge's tests done" ) &
( CWPY=$CWPY TURN=0 TEST_ARGS="--hold_i 0.3" TAG=PH OUTD=cw5_hold CHAINS=${CHAINS:-4} \
    bash scripts/run_cw_turn_test.sh; log "the hold's tests done" ) &                  # (c) OBS 5.239
( CWPY=$CWPY TURN=0 TEST_ARGS="--hold_i 0.3 --tilt_grip 1" TAG=PB OUTD=cw5_both CHAINS=${CHAINS:-4} \
    bash scripts/run_cw_turn_test.sh; log "hold and tilt's tests done" ) &
( CWPY=$CWPY TURN=0 GDIR=results/cw5_gut2 LIFE=PL ARM_ENV="MU_GRIP_PARTS=2" TEST_ARGS="--hold_i 0.3" TAG=PLH \
    OUTD=cw5_hold_pl CHAINS=${CHAINS:-4} bash scripts/run_cw_turn_test.sh; log "the hold's tests on learned grips done" ) &
ACT="MU_HONEST=1 MU_STRUCTURE=act MU_MOTOR=learned MU_REPEAT=1 MU_JUMP=1 MU_EXPLAIN=both MU_SCHEMA=1"   # (PJ45S)
for s in 0 1 2 3 4; do
  ( if [ ! -f $N/minds/P45_rel_s$s.pkl ]; then
      $MW scripts/teach_relations_mw.py --mind $N/minds/P45_s$s.pkl --out $N/minds/P45_rel_s$s.pkl --train all --goals 5 \
        > $N/logs/teach_s$s.log 2>&1 || { log "teach s$s FAILED"; exit 1; }
    fi
    env $ACT $MW scripts/trace_mw_goals.py --mind $N/minds/P45_rel_s$s.pkl --models $N/models/L45_s$s \
      --goals box-close-v3:0,1,2,3,4,5,6,7,8,9 --out $N/trace/s$s --workers ${TRACE_WORKERS:-10} > $N/logs/trace_s$s.log 2>&1 \
      && log "trace s$s done" || log "trace s$s FAILED" ) &
done
wait
log "all done"; touch $N/done
