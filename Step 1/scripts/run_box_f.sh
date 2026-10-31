#!/usr/bin/env bash
# OBS 5.265 on one box, from "Step 1" (launch_box_f.sh stages and starts it), with ADR-E80's body and --H 150:
#   (1) practice what fails (cw_practice5.py): each life P_s0-4 (results/cw5_gut/lives) practises picking and pushing
#       in the training space; its practised memory in results/cw5_practice/lives/P_s<s>;
#   (2) the test, development worlds, both arms on this machine: P_far (the life's own memory; tag PFB,
#       results/cw5_far_b) and P_practised (tag PPR, results/cw5_practised), starting once every life has practised;
#   (3) beside them, the rollout GIFs (run_gifs_box.sh: last night's configuration against tonight's).
# Env: CWPY, CHAINS (tests at once per arm, default 5), PRACTICE_W (worlds a practice round, default 32), NO_WB=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; C=results/boxf; mkdir -p $C/logs
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/logs/queue.log; }
[ -x "$CWPY" ] || bash scripts/check_causalworld.sh > $C/logs/cw_setup.log 2>&1        # CausalWorld's own Python 3.8
$CWPY -c "import causal_world" >> $C/logs/cw_setup.log 2>&1 || log "CausalWorld setup FAILED"
$PY -c "import wandb, yaml" 2>/dev/null || $PY -m pip install -q wandb pyyaml >> $C/logs/cw_setup.log 2>&1
log "setup done"
OUTS="results/cw5_practice results/cw5_far_b results/cw5_practised results/gifs_night"; mkdir -p $OUTS
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name boxf " > /dev/null || \
  ( $PY scripts/wb_stream.py --name boxf --until $C/done $OUTS $C/logs > $C/logs/wb_stream.txt 2>&1 & )   # one stream
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1"
CH=${CHAINS:-5}
( CWPY=$CWPY TURN=0 ARM_ENV="$BODY" TEST_ARGS="--H 150" TAG=PFB OUTD=cw5_far_b CHAINS=$CH bash scripts/run_cw_turn_test.sh
  log "P_far done" ) &                                                                 # (2) the life's own memory
( bash scripts/run_gifs_box.sh > $C/logs/gifs.txt 2>&1; log "GIFs done" ) &          # (3)
mkdir -p results/cw5_practice/lives results/cw5_practice/models
for s in 0 1 2 3 4; do                                                                # (1) practice, every life
  ln -sfn "$(pwd)/results/cw5_gut/models/s$s" results/cw5_practice/models/s$s
  ( env $BODY CW_PY=$CWPY $PY scripts/cw_practice5.py --life results/cw5_gut/lives/P_s$s \
        --model results/cw5_gut/models/s$s/objworld.pt --hand results/cw5_gut/models/s$s/hand.pt \
        --out results/cw5_practice/lives/P_s$s --seed $s --W ${PRACTICE_W:-32} --rounds 12 --master 0.95 --H 150 \
        > $C/logs/practice_s$s.log 2>&1 && log "practice s$s done" || log "practice s$s FAILED" ) &
  sleep 20
done
while [ "$(grep -c 'practice s[0-9] \(done\|FAILED\)' $C/logs/queue.log)" -lt 5 ]; do sleep 30; done
( CWPY=$CWPY TURN=0 GDIR=results/cw5_practice LIFE=P ARM_ENV="$BODY" TEST_ARGS="--H 150" TAG=PPR OUTD=cw5_practised \
    CHAINS=$CH bash scripts/run_cw_turn_test.sh; log "P_practised done" ) &           # (2) the practised memory
wait
log "all done"; touch $C/done
