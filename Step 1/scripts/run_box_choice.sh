#!/usr/bin/env bash
# OBS 5.281's choice probe on box F, from "Step 1" (recorded only): does each imagination choose the better of MU's own
# candidate grips? Life LIFE's practised mind (results/cw5_practice_v2/lives/P_s<LIFE>), its models before and after
# grasping play (probe_cw_choice.py). Touches results/cw5_grasp/logs/done_choice_s<LIFE>.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; export CW_PY=$CWPY
s=${LIFE:-0}; G=results/cw5_grasp; C=$G/logs; MO=results/cw5_gut/models/s$s
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 MU_LIFT_GUIDE=1"
W=$MO/objworld.pt; GW=$G/models/grasp_s$s/objworld.pt; H=$MO/hand.pt; GH=$G/models/grasp_s$s/hand.pt
echo "$(date -u +%H:%M:%S) choice probe, life $s, started" >> $C/queue_dx.log
if env $BODY $PY scripts/probe_cw_choice.py --life_dir results/cw5_practice_v2/lives/P_s$s --life $s --hand $H \
     --models $W,$GW,$GW --hands $H,$H,$GH --names oo,go,gg --out $G/probe --groups 4 --k 16 --batches 12 --H 150 \
     --tag _s$s > $C/choice_s$s.txt 2>&1; then echo "$(date -u +%H:%M:%S) choice probe, life $s, done" >> $C/queue_dx.log
else echo "$(date -u +%H:%M:%S) choice probe, life $s, FAILED" >> $C/queue_dx.log; fi
touch $C/done_choice_s$s
