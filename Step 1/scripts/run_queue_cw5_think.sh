#!/usr/bin/env bash
# MU-3, week 1 (math/18_mu_thinks.md, ADR-E55): predictions T1 (one-shot transfer of a felt lift by isomorphism) and
# T2 (towers by composition) on CausalWorld. MU's felt memory: its own lucky lifts in play (the first play of
# pick-and-place, uploaded, and a second play of all seven tasks, recollected here: its seeds are stable). Then MU-3 on
# pick_and_place, picking, stacking2, pushing (P0, 20 worlds) and towers (D0). At most four heavy processes.
#   bash scripts/run_queue_cw5_think.sh            (on the box, from "Step 1"; started by scripts/launch_think5.sh)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=/venv/main/bin/python
R=results; OB=$R/cw_objects5; TH=$R/cw_think5; mkdir -p $OB/play2 $OB/play1 $TH
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
heavy() { pgrep -fc '^/venv/main/bin/python scripts/(cw_test5|collect_objects5|train_objworld5|cw_objplan_test5|cw_think_test5|loto_objworld5|train_hand5)\.py'; }
slot() { sleep 20; while [ "$(heavy)" -ge 4 ]; do sleep 15; done; }
[ -x /tmp/cw38/bin/python ] || bash scripts/check_causalworld.sh > $R/cw_setup.log 2>&1
/tmp/cw38/bin/python -c "import causal_world" || { log "CausalWorld setup FAILED"; mark THINK; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/cw_setup.log 2>&1
mark setup
( $PY scripts/wb_stream.py --name think5 --until $R/cw_stage_think5.done $TH > $R/wb_stream_think5.txt 2>&1 & )
log "think5: MU-3 week 1 (T1, T2): play, then five tasks"
/tmp/cw38/bin/python - > $TH/episode_lengths.txt 2>&1 <<'PYEOF'
from causal_world.task_generators import generate_task
from causal_world.envs import CausalWorld
for t in ("pushing", "picking", "pick_and_place", "stacking2", "towers"):
    try:
        env = CausalWorld(task=generate_task(task_generator_id=t), skip_frame=10, action_mode="end_effector_positions")
        print(t, "default episode length", env._max_episode_length, "steps at skip_frame 10;",
              round(env._max_episode_length * env.dt, 2), "s")
        env.close()
    except Exception as e:
        print(t, "could not read:", e)
PYEOF
[ -f $OB/play2/towers.npz ] || $PY scripts/collect_objects5.py \
    --tasks pushing,picking,stacking2,pick_and_place,towers,general,creative_stacked_blocks --out $OB/play2 --n 64 \
    --episodes 20 > $OB/play2/collect.txt 2>&1 || log "think5: play FAILED"
mark play
th() { local task=$1; shift
       $PY scripts/cw_think_test5.py --task $task --plays $OB/play1,$OB/play2 --out $TH "$@" > $TH/t_$task.txt 2>&1 \
           && mark think_$task || log "think5: $task FAILED"; }
for task in pick_and_place picking stacking2 pushing; do slot; ( th $task --protocols P0 ) & done
slot; ( th towers --protocols D0 ) &
sleep 60; while [ "$(pgrep -fc '^/venv/main/bin/python scripts/cw_think_test5.py')" -gt 0 ]; do sleep 30; done
mark think5
mark THINK
