#!/usr/bin/env bash
# MU's learned models on the Sawyer, second run (ADR-E65). On the box, from "Step 1"; started by launch_mw_v2.sh.
#   collect  play and practice in all 45 of ML45's training tasks: 9 groups of 5 in parallel (at most 4 at once); the
#            ten dev-test tasks in their own two groups, so a mind without them can be merged
#   merge    mind_dev (the 35 dev-train tasks) and mind_all (all 45)
#   train    world models whose members each learn from 75% of the tasks (train_objworld_mw.py) and hand models: one
#            pair on the 35 dev-train tasks, one pair on all 45
#   q12      on the dev pair: prediction in never-played scenes; imagined structure against the simulator's, and how
#            often "sure" is right
#   dev      the development split, goal hidden, through the dev pair: each scene experimented once and paid for
#   final    only with FINAL=1: ML45's five test tasks, 10 goals each, goal hidden (meta-test protocol), through the
#            all-45 pair, and through the simulator from the same mind
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}   # (overridable for a rehearsal)
PRACTICE=${PRACTICE:-10}; STEPS=${STEPS:-20000}; SEEDS=${SEEDS:-4}; FSEEDS=${FSEEDS:-10}
R=results; L=$R/mw_v2; D=$L/data; mkdir -p $D $L/dev $L/all $L/final
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/mw_queue.log; }
mark() { touch "$R/mw2_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc "^$MW scripts/(collect_mw|eval_mw_learned)\.py|^$PY scripts/train_(objworld_mw|hand5)\.py"; }
slot() { sleep 10; while [ "$(heavy)" -ge 4 ]; do sleep 10; done; }
drain() { sleep 30; while [ "$(heavy)" -gt 0 ]; do sleep 15; done; }
if [ ! -x "$MW" ]; then
  { command -v uv >/dev/null || pip install -q uv
    uv venv -q -p $PY --system-site-packages /tmp/mw312
    uv pip install -q --python $MW metaworld==3.1.1 packaging; } >> $R/mw_setup.log 2>&1
fi
$MW -c "import metaworld, mujoco, torch" >> $R/mw_setup.log 2>&1 || { log "setup FAILED"; mark MW; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/mw_setup.log 2>&1
[ "${NO_WB:-0}" = 1 ] || ( $PY scripts/wb_stream.py --name mw_v2 --until $R/mw2_stage_MW.done $L $R/mw_queue.log > $R/wb_stream_mw2.txt 2>&1 & )
mark setup
TGROUPS=${TGROUPS_OVERRIDE:-}; [ -n "$TGROUPS" ] || TGROUPS=$($MW - <<'PY'
import metaworld.env_dict as E
dev_test = ['assembly-v3','button-press-v3','button-press-wall-v3','disassemble-v3','faucet-open-v3','hammer-v3',
            'handle-pull-side-v3','pick-out-of-hole-v3','pick-place-wall-v3','stick-push-v3']
tr = [t for t in E.ML45_V3['train'] if t not in dev_test]
groups = [tr[i:i + 5] for i in range(0, len(tr), 5)] + [dev_test[:5], dev_test[5:]]
print(" ".join(",".join(g) for g in groups))
PY
)
log "collect: $(echo $TGROUPS | wc -w) groups"
g=0
for grp in $TGROUPS; do
  slot; ( $MW scripts/collect_mw.py --tasks $grp --out $D --practice $PRACTICE --mind-out mind_g$g.pkl > $L/collect_g$g.txt 2>&1 \
          || log "collect group $g FAILED" ) &
  g=$((g + 1))
done
drain; mark collect
NG=$(echo $TGROUPS | wc -w); NDEV=$((NG - 2))
$MW scripts/merge_minds_mw.py --out $D/mind_dev.pkl $(for i in $(seq 0 $((NDEV - 1))); do echo $D/mind_g$i.pkl; done) >> $L/merge.txt 2>&1
$MW scripts/merge_minds_mw.py --out $D/mind_all.pkl $(for i in $(seq 0 $((NG - 1))); do echo $D/mind_g$i.pkl; done) >> $L/merge.txt 2>&1
mark merge
DEVTEST=${DEVTEST_OVERRIDE:-"assembly-v3 button-press-v3 button-press-wall-v3 disassemble-v3 faucet-open-v3 hammer-v3 handle-pull-side-v3 pick-out-of-hole-v3 pick-place-wall-v3 stick-push-v3"}
ALL=$(ls $D/*.npz | xargs -n1 basename | sed 's/\.npz$//' | paste -sd, -)
DEVTRAIN=$(ls $D/*.npz | xargs -n1 basename | sed 's/\.npz$//' | grep -v -E "^($(echo $DEVTEST | sed 's/ /|/g'))__" | paste -sd, -)
log "train: dev pair on $(echo $DEVTRAIN | tr ',' '\n' | wc -l) files, all pair on $(echo $ALL | tr ',' '\n' | wc -l)"
( $PY scripts/train_objworld_mw.py --data $D --tasks $DEVTRAIN --out $L/dev/objworld.pt --steps $STEPS > $L/dev/train_objworld.txt 2>&1 || log "train dev objworld FAILED" ) &
( $PY scripts/train_hand5.py --data $D --tasks $DEVTRAIN --out $L/dev/hand.pt --steps $STEPS > $L/dev/train_hand.txt 2>&1 || log "train dev hand FAILED" ) &
( $PY scripts/train_objworld_mw.py --data $D --tasks $ALL --out $L/all/objworld.pt --steps $STEPS > $L/all/train_objworld.txt 2>&1 || log "train all objworld FAILED" ) &
( $PY scripts/train_hand5.py --data $D --tasks $ALL --out $L/all/hand.pt --steps $STEPS > $L/all/train_hand.txt 2>&1 || log "train all hand FAILED" ) &
wait
[ -f $L/dev/objworld.pt ] && [ -f $L/dev/hand.pt ] || { log "train: no dev models; stopping"; mark MW; exit 1; }
mark train
$MW scripts/eval_mw_learned.py --models $L/dev --part predict,probe --tasks ${QTASKS:-$(echo $DEVTEST | tr ' ' ',')} --seeds $SEEDS --out $L/dev > $L/dev/eval_q12.txt 2>&1 || log "q12 FAILED"
mark q12
for t in $DEVTEST; do
  slot; ( $MW scripts/eval_mw_learned.py --models $L/dev --mind $D/mind_dev.pkl --part dev --tasks $t --seeds $SEEDS --out $L/dev \
            > $L/dev/eval_dev_$t.txt 2>&1 || log "dev $t FAILED" ) &
done
drain; mark dev
if [ "${FINAL:-0}" = 1 ]; then
  ML45TEST=${ML45TEST_OVERRIDE:-$($MW -c "import metaworld.env_dict as E; print(' '.join(E.ML45_V3['test']))")}
  log "final: ML45 test $ML45TEST"
  for part in dev dev_oracle; do
    for t in $ML45TEST; do
      slot; ( $MW scripts/eval_mw_learned.py --models $L/all --mind $D/mind_all.pkl --part $part --tasks $t --seeds $FSEEDS \
                --out $L/final > $L/final/eval_${part}_$t.txt 2>&1 || log "final $part $t FAILED" ) &
    done
  done
  drain; mark final
fi
mark MW
