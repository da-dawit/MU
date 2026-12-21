#!/usr/bin/env bash
# OBS 5.283's test on box F, from "Step 1": PV2's lives (results/cw5_practice_v2/lives/P_s*, OBS 5.279) tested on the
# development worlds of all four tasks with imagination from grasping play: the grasp world model and the grasp hand
# imagine (MU_IMAGINE_HAND=auto), the body keeps the life's own hand (tag GIV2, results/cw5_gi_tests). The comparison
# is PV2 itself (results/cw5_practised_v2: the same memory, body and --H 150, the original models). First each life's
# grasp hand (train_hand5.py on its play and grasping play, the life's recipe), once its grasping play is done; then it
# waits for the grasp world models and for run_box_p2.sh's tests to end. Touches results/cw5_gi/done.
# Env: CWPY, SEEDS (default "0 1 2 3 4"), CHAINS (default 5), NO_WB=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; export CW_PY=$CWPY
G=results/cw5_grasp; MK=$G/marks; O=results/cw5_gi; mkdir -p $O/logs $O/lives $O/models; SEEDS=${SEEDS:-"0 1 2 3 4"}
ALL7=pushing,picking,stacking2,pick_and_place,towers,general,creative_stacked_blocks
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 MU_LIFT_GUIDE=1"
log() { echo "$(date -u +%H:%M:%S) $*" >> $O/logs/queue.log; }
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name cw5_gi " > /dev/null || \
  ( $PY scripts/wb_stream.py --name cw5_gi --until $O/done $O results/cw5_gi_tests > $O/logs/wb_stream.txt 2>&1 & )
grasped() { if [ "$1" = 0 ]; then grep -q "^[0-9:]* grasp_s0 done" $G/logs/queue.log 2>/dev/null; else [ -f $MK/grasp_s$1.ok ]; fi; }
modelled() { grep -qh "^[0-9:]* grasp_model_s$1 done" $G/logs/queue.log $G/logs/queue5.log 2>/dev/null; }
ready() { [ -f results/boxp2/done ] || return 1; for s in $SEEDS; do modelled $s || return 1; done; }
log "started: each life's grasp hand, then GIV2 (OBS 5.283)"
for s in $SEEDS; do
  until grasped $s; do sleep 60; done
  if [ ! -f $G/models/grasp_s$s/hand.pt ]; then
    mkdir -p $G/models/grasp_s$s
    if $PY scripts/train_hand5.py --data $G/play/G_s$s,$G/grasp/G_s$s --tasks $ALL7 --out $G/models/grasp_s$s/hand.pt \
         --steps 20000 --seed $s > $O/logs/hand_s$s.txt 2>&1; then log "hand s$s done"; else log "hand s$s FAILED"; touch $O/done; exit 1; fi
  fi
done
until ready; do sleep 60; done
for s in $SEEDS; do
  ln -sfn "$(pwd)/results/cw5_practice_v2/lives/P_s$s" $O/lives/P_s$s; mkdir -p $O/models/s$s
  ln -sfn "$(pwd)/$G/models/grasp_s$s/objworld.pt" $O/models/s$s/objworld.pt
  ln -sfn "$(pwd)/$G/models/grasp_s$s/hand.pt" $O/models/s$s/imagine_hand.pt
  ln -sfn "$(pwd)/results/cw5_gut/models/s$s/hand.pt" $O/models/s$s/hand.pt
done
log "every model ready; GIV2 started"
CWPY=$CWPY TURN=0 GDIR=$O LIFE=P ARM_ENV="$BODY MU_IMAGINE_HAND=auto" TEST_ARGS="--H 150" SEEDS="$SEEDS" \
  TASKS="picking pushing pick_and_place stacking2" TAG=GIV2 OUTD=cw5_gi_tests CHAINS=${CHAINS:-5} bash scripts/run_cw_turn_test.sh
log "all done"; touch $O/done
