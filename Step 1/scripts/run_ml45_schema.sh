#!/usr/bin/env bash
# ML45 with schemas (OBS 5.222, declared before the run; gate S held on development, OBS 5.221): each ML45 life's P45
# mind is given the parent's pointing in all 45 training tasks (teach_relations_mw.py --train all --goals 5), then
# ML45's five test tasks x 10 goals, both ways: PJ45S (schemas), PJ45S_lesion (as many places at random), PJ45A (the
# pointing, no schemas). Beside box5 on its box, from "Step 1"; results in results/box5/ml45 (pulled by watch_box5.sh).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
MW=${MW:-/tmp/mw312/bin/python}; B5=results/box5; M=$B5/minds; MO=$B5/models; X=$B5/ml45; L=$B5/logs
log() { echo "$(date -u +%H:%M:%S) ml45 schema: $*" >> results/box5_queue.log; }
T=$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML45_V3['test']))")
ACT="MU_HONEST=1 MU_STRUCTURE=act MU_MOTOR=learned MU_REPEAT=1 MU_EVAL_BOTH=1 MU_JUMP=1 MU_EXPLAIN=both"
for s in ${LIVES45:-0 1 2 3 4}; do
  [ -f $M/P45_rel_s$s.ok ] || { $MW scripts/teach_relations_mw.py --mind $M/P45_s$s.pkl --out $M/P45_rel_s$s.pkl --train all --goals 5 \
      > $L/teach_P45_rel_s$s.log 2>&1 && touch $M/P45_rel_s$s.ok || { log "teach P45_rel_s$s FAILED"; continue; }; }
  for arm in PJ45S:1 PJ45S_lesion:lesion PJ45A:0; do
    a=${arm%%:*}; sch=${arm##*:}
    grep -q "^== " $X/${a}_s$s.txt 2>/dev/null && continue
    env $ACT MU_SCHEMA=$sch $MW scripts/dev_eval_mw.py --tasks $T --goals 10 --workers ${WORKERS:-16} --mind $M/P45_rel_s$s.pkl \
      --models $MO/L45_s$s --out $X/${a}_s$s.txt --out-own $X/${a}_own_s$s.txt > $L/ml45_${a}_s$s.log 2>&1 \
      && log "$a s$s done" || log "$a s$s FAILED"
  done
done
log "all done"
