#!/usr/bin/env bash
# Does learning to pick help pushing? (OBS 5.113) A pushing-only life with the two-task life's exact recipe (OBS 5.109:
# 256 simulators, babbling with the grasp reflex, 3 play + 6 practice rounds, 30 consolidation epochs, the same acting),
# then its pushing protocols at 100 episodes, paired with the two-task life's (seeds 10,000*i + j).
#   bash scripts/run_queue_cw3.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=/venv/main/bin/python
R=results
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue3.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
log "pushing-only life started"
$PY scripts/cw_life.py --tasks pushing --out $R/cw_life_push --workers 256 --practice 6 --track_every 3 --final_epochs 30 \
    --final 0 --mind_pushing "$B" > $R/cw_life_push_stdout.txt 2>&1 && mark push_life || { log "push life FAILED"; mark PUSHONLY; exit 1; }
$PY scripts/cw_life.py --tasks pushing --model $R/cw_life_push/model.pt --out $R/cw_life_push --final 100 \
    --mind_pushing "$B" > $R/cw_life_push_test.txt 2>&1 && mark push_test
mark PUSHONLY
