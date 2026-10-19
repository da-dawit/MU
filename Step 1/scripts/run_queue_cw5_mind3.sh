#!/usr/bin/env bash
# MU-3 with a body and emotion (ADR-E57; cw_mind3), in four stages; each stage has one W&B stream, and the Mac's
# watcher (watch_cw2.sh) pulls results as they land.
#   play  the seven tasks' play into play2/ if it is missing (its lucky lifts are MU-3's felt memory, as in OBS 5.155),
#         then that memory saved as felt_memory.pkl (it travels as episodes from now on)
#   H     the habit's two fixes against MU-3 v8 on the mass protocols, the same worlds: hold (the felt weight held),
#         tilt (a twisting block squeezed), both; pick_habit5.py chooses by its pre-registered rule
#   L     MU-3's life with the chosen habit: a smoke run first, then 64 robots x 6 rounds x 4 tasks
#   T     every protocol of the four benchmark tasks: emotion (kappa 2), fixed (the habit, the same body and feeling
#         beside it), z_mean (the feeling held at its life's mean); report_mind3.py
#   bash scripts/run_queue_cw5_mind3.sh            (on the box, from "Step 1")
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; OB=$R/cw_objects5; TH=$R/cw_think5; LF=$R/cw_think_life5; MEM=$TH/felt_memory.pkl
mkdir -p $OB/play1 $OB/play2 $TH $LF
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(collect_objects5|cw_think_test5|cw_think_life5)\.py'; }
slot() { sleep 10; while [ "$(heavy)" -ge 4 ]; do sleep 10; done; }
waitall() { sleep 20; while [ "$(pgrep -fc "^/venv/main/bin/python scripts/$1\.py")" -gt 0 ]; do sleep 15; done; }
th() { local task=$1 tag=$2; shift 2
       $PY scripts/cw_think_test5.py --task $task --plays $MEM --out $TH --tag $tag "$@" > $TH/t_$task$tag.txt 2>&1 \
           || log "mind3: $task$tag FAILED"; }

# play: MU-3's felt memory (brought along if it was pulled before; else from play, as OBS 5.155's runs had it)
if [ ! -f $MEM ]; then
    log "mind3: play"
    [ -f $OB/play2/towers.npz ] || $PY scripts/collect_objects5.py \
        --tasks pushing,picking,stacking2,pick_and_place,towers,general,creative_stacked_blocks --out $OB/play2 --n 64 \
        --episodes 20 > $OB/play2/collect.txt 2>&1 || log "mind3: play FAILED"
    $PY -c "
import pickle, sys; sys.path.insert(0, 'scripts')
from cw_think_test5 import felt_memory
m = felt_memory('$OB/play1,$OB/play2', print); pickle.dump(m, open('$MEM', 'wb'))
" > $TH/felt_memory.txt 2>&1 || log "mind3: felt memory FAILED"
    log "mind3: $(grep -c 'felt lifts from' $TH/felt_memory.txt) plays; $(tail -1 $TH/felt_memory.txt)"
fi
[ -f $MEM ] || { log "mind3: no felt memory, stopping"; mark ALL; exit 1; }
mark mind3_play

# H: the habit's fixes, paired against v8
( $PY scripts/wb_stream.py --name mind3_H --until $R/cw_stage_mind3_H.done $TH > $R/wb_stream_mind3_H.txt 2>&1 & )
log "mind3 H: the habit's fixes on the mass protocols"
for task in pick_and_place stacking2 picking pushing; do
    case $task in pushing) P=P0,P2,P8;; picking) P=P0,P1,P2,P8,P11;; *) P=P0,P1,P2;; esac
    slot; ( th $task _H8 --protocols $P --hold_i 0 --tilt_grip 0 ) &
    slot; ( th $task _Hhold --protocols $P --hold_i 0.3 --tilt_grip 0 ) &
    slot; ( th $task _Htilt --protocols $P --hold_i 0 --tilt_grip 1 ) &
    slot; ( th $task _Hboth --protocols $P --hold_i 0.3 --tilt_grip 1 ) &
done
waitall cw_think_test5
FLAGS=$($PY scripts/pick_habit5.py $TH 2> $TH/pick_habit.txt | tail -1)
log "mind3 H: the habit for the life: ${FLAGS:-none chosen, v8} ($(tail -1 $TH/pick_habit.txt))"
[ -n "$FLAGS" ] || FLAGS="--hold_i 0 --tilt_grip 0"
mark mind3_H

# L: the life (a smoke run first: a box-only failure costs minutes, not the life)
( $PY scripts/wb_stream.py --name mind3_L --until $R/cw_stage_mind3_L.done $LF > $R/wb_stream_mind3_L.txt 2>&1 & )
log "mind3 L: smoke"
$PY scripts/cw_think_life5.py --out $LF/smoke --plays $MEM --smoke $FLAGS > $LF/smoke_stdout.txt 2>&1 \
    || { log "mind3 L: smoke FAILED (see $LF/smoke_stdout.txt)"; mark mind3_L; exit 1; }
log "mind3 L: the life, $FLAGS"
$PY scripts/cw_think_life5.py --out $LF --plays $MEM $FLAGS > $LF/stdout.txt 2>&1 || log "mind3 L: life FAILED"
mark mind3_L
[ -f $LF/lives.npz ] || exit 1

# T: emotion against the habit on every protocol (the longest tasks first)
( $PY scripts/wb_stream.py --name mind3_T --until $R/cw_stage_mind3_T.done $TH > $R/wb_stream_mind3_T.txt 2>&1 & )
log "mind3 T: emotion, fixed, z_mean on every protocol"
P=P0,P1,P2,P3,P4,P5,P6,P7,P8,P9,P10,P11
for task in pick_and_place stacking2 picking pushing; do
    for arm in emotion fixed z_mean; do
        slot; ( th $task _M$arm --protocols $P --mind3 $LF --arm $arm ) &
    done
done
waitall cw_think_test5
$PY scripts/report_mind3.py $TH > $TH/report_mind3.txt 2>&1
for arm in emotion fixed; do $PY scripts/report_think5.py $TH _M$arm > $TH/report_think5_M$arm.txt 2>&1; done
mark mind3_T
mark ALL
