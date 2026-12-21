#!/usr/bin/env bash
# OBS 5.281's follow-up diagnosis on box F, from "Step 1" (recorded only): why are imagined lifts a third of the real?
# A life's hand model trained on play and grasping play too (train_hand5.py, the life's recipe); both hands judged on
# held-out grasping play (eval_hand5.py); the world models' rise over 20, 60 and 150 steps on the recorded hand
# (eval_objworld5.py); and imagination against reality with each world model and each hand (probe_cw_imagine2.py
# --hands, the body always the life's own hand), traces kept. Touches results/cw5_grasp/logs/done_dx.
# Env: CWPY, LIFE (default 0).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; export CW_PY=$CWPY
s=${LIFE:-0}; G=results/cw5_grasp; C=$G/logs; MO=results/cw5_gut/models/s$s
BENCH=pushing,picking,stacking2,pick_and_place; OTHER=towers,general,creative_stacked_blocks; ALL7=$BENCH,$OTHER
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 MU_LIFT_GUIDE=1"
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/queue_dx.log; }
step() { log "$1 started"; if bash -c "$2"; then log "$1 done"; else log "$1 FAILED"; touch $C/done_dx; exit 1; fi; }
log "started: life $s, hands and horizons (OBS 5.281's follow-up)"
step hand_s$s "$PY scripts/train_hand5.py --data $G/play/G_s$s,$G/grasp/G_s$s --tasks $ALL7 --out $G/models/grasp_s$s/hand.pt --steps 20000 --seed $s > $C/hand_grasp_s$s.txt 2>&1"
step hands_fit_s$s "$PY scripts/eval_hand5.py --hands $MO/hand.pt,$G/models/grasp_s$s/hand.pt --names orig,grasp --data $G/grasp/G_s$s --tasks $BENCH --out $G/probe/hands_grasp_s$s.json > $C/hands_fit_s$s.txt 2>&1 && $PY scripts/eval_hand5.py --hands $MO/hand.pt,$G/models/grasp_s$s/hand.pt --names orig,grasp --data $G/play/G_s$s --tasks $ALL7 --out $G/probe/hands_play_s$s.json >> $C/hands_fit_s$s.txt 2>&1"
step horizons_s$s "$PY scripts/eval_objworld5.py --models $MO/objworld.pt,$G/models/grasp_s$s/objworld.pt --names orig,grasp --data $G/grasp/G_s$s --tasks picking,pick_and_place,stacking2 --k 20,60,150 --windows 8000 --out $G/probe/horizons_s$s.json > $C/horizons_s$s.txt 2>&1"
W=$MO/objworld.pt; GW=$G/models/grasp_s$s/objworld.pt; H=$MO/hand.pt; GH=$G/models/grasp_s$s/hand.pt
step imagine_dx_s$s "env $BODY $PY scripts/probe_cw_imagine2.py --hand $H --models $W,$GW,$GW,$W --hands $H,$H,$GH,$GH --names oo,go,gg,og --life $s --tasks picking,pick_and_place,stacking2,pushing --n 64 --reps 2 --H 150 --trace 8 --out $G/probe --tag _dx_s$s > $C/imagine_dx_s$s.txt 2>&1"
log "all done"; touch $C/done_dx
