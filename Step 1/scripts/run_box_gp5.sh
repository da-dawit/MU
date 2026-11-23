#!/usr/bin/env bash
# OBS 5.281 for more lives on box F, from "Step 1": run_box_gp.sh's chain for each life in LIFES (PAR chains at once,
# each one job at a time), every step skipped once done (results/cw5_grasp/marks). Life 0 ran under run_box_gp.sh.
# Touches results/cw5_grasp/logs/done5 when all lives are done.
# Env: CWPY, LIFES (default "1 2 3 4"), PAR (default 2), NO_WB=1.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; CWPY=${CWPY:-/tmp/cw38/bin/python}; export CW_PY=$CWPY
G=results/cw5_grasp; C=$G/logs; MK=$G/marks; mkdir -p $C $MK $G/play $G/grasp $G/probe
BENCH=pushing,picking,stacking2,pick_and_place; OTHER=towers,general,creative_stacked_blocks; ALL7=$BENCH,$OTHER
BODY="MU_GRIP_REFLEX=1 MU_GRIP_EASE=1 MU_PLACE=1 MU_NUDGE=0.25 MU_LEND_FLOOR=0 MU_EFFORT=0.5 MU_GRIP_MEMORY=1 MU_LIFT_GUIDE=1"
LIFES=${LIFES:-"1 2 3 4"}; PAR=${PAR:-2}
log() { echo "$(date -u +%H:%M:%S) $*" >> $C/queue5.log; }
[ "${NO_WB:-0}" = 1 ] || pgrep -f "^$PY scripts/wb_stream.py --name cw5_grasp5 " > /dev/null || \
  ( $PY scripts/wb_stream.py --name cw5_grasp5 --until $C/done5 $G/models $G/probe $C > $C/wb_stream5.txt 2>&1 & )
step() {   # name, command: skipped if done; a failure ends this life's chain
  [ -f $MK/$1.ok ] && return 0
  log "$1 started"
  if bash -c "$2"; then touch $MK/$1.ok; log "$1 done"; else log "$1 FAILED"; return 1; fi
}
chain() {
  local s=$1 MO=results/cw5_gut/models/s$1
  mkdir -p $G/models/replay_s$s $G/models/grasp_s$s
  local M="$MO/objworld.pt,$G/models/replay_s$s/objworld.pt,$G/models/grasp_s$s/objworld.pt"
  step play_s$s "$PY scripts/collect_objects5.py --tasks $BENCH --out $G/play/G_s$s --n 64 --worlds P10 --spaces A --episodes 40 --seed $((5150 + 100 * s)) --world_seed0 $((2000000 + 10000 * s)) > $C/play_G_s$s.txt 2>&1 && $PY scripts/collect_objects5.py --tasks $OTHER --out $G/play/G_s$s --n 64 --worlds P10 --spaces A --episodes 20 --seed $((5150 + 100 * s)) --world_seed0 $((2000000 + 10000 * s)) >> $C/play_G_s$s.txt 2>&1" &&
  step grasp_s$s "env $BODY $PY scripts/play_cw_grasp.py --hand $MO/hand.pt --out $G/grasp/G_s$s --life $s --tasks $BENCH --episodes 20 --n 64 --ep 250 > $C/grasp_G_s$s.txt 2>&1" &&
  step replay_model_s$s "$PY scripts/train_objworld5.py --data $G/play/G_s$s --tasks $ALL7 --out $G/models/replay_s$s/objworld.pt --steps 20000 --seed $s > $C/models_replay_s$s.txt 2>&1" &&
  step grasp_model_s$s "$PY scripts/train_objworld5.py --data $G/play/G_s$s,$G/grasp/G_s$s --tasks $ALL7 --out $G/models/grasp_s$s/objworld.pt --steps 20000 --seed $s > $C/models_grasp_s$s.txt 2>&1" &&
  step fit_s$s "$PY scripts/eval_objworld5.py --models $M --names orig,replay,grasp --data $G/grasp/G_s$s --tasks $BENCH --out $G/probe/fit_grasp_s$s.json > $C/fit_s$s.txt 2>&1 && $PY scripts/eval_objworld5.py --models $M --names orig,replay,grasp --data $G/play/G_s$s --tasks $ALL7 --out $G/probe/fit_play_s$s.json >> $C/fit_s$s.txt 2>&1" &&
  step imagine_s$s "env $BODY $PY scripts/probe_cw_imagine2.py --hand $MO/hand.pt --models $M --names orig,replay,grasp --life $s --tasks picking,pick_and_place,stacking2,pushing --n 64 --reps 2 --H 150 --out $G/probe --tag _s$s > $C/imagine_s$s.txt 2>&1" &&
  log "life $s done"
}
log "started: lives $LIFES, $PAR at once (OBS 5.281)"
running=0
for s in $LIFES; do
  chain $s & running=$((running + 1)); sleep 20
  if [ $running -ge $PAR ]; then wait -n; running=$((running - 1)); fi
done
wait
log "all done"; touch $C/done5
