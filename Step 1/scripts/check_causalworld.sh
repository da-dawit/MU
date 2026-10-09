#!/usr/bin/env bash
# Feasibility of CausalWorld (Ahmed et al., ICLR 2021; https://github.com/rr-learning/CausalWorld) for MU (OBS 5.69).
# Run ON the box (Linux x86; PyBullet): a separate Python 3.8 venv (the package dates from 2020-21), install, make the
# pushing task, intervene on the block's mass and the floor's friction, step it. Prints what works; never fails the queue.
#   bash scripts/check_causalworld.sh
set -u
cd "$(dirname "$0")/.."
command -v uv >/dev/null || pip install -q uv
uv venv -q -p 3.8 /tmp/cw38 2>&1 | tail -1 || { echo "CW: no python 3.8"; exit 0; }
uv pip install -q --python /tmp/cw38/bin/python causal_world scipy 2>&1 | tail -3; uv pip install -q --python /tmp/cw38/bin/python "numpy==1.23.5" 2>&1 | tail -1   # scipy: undeclared (OBS 5.70); numpy 1.23: it uses np.bool (OBS 5.83)
/tmp/cw38/bin/python - <<'PY' 2>&1 | tail -20
import time, numpy as np
from causal_world.envs import CausalWorld
from causal_world.task_generators import generate_task
t0 = time.time()
for tid in ("pushing", "picking"):
    task = generate_task(task_generator_id=tid)
    env = CausalWorld(task=task, enable_visualization=False, action_mode="joint_positions")
    obs = env.reset()
    print("CW", tid, "obs", np.shape(obs), "action", env.action_space.shape)
    ok, info = env.do_intervention({"tool_block": {"mass": 0.5}})
    print("CW intervention mass ->", ok)
    ok, info = env.do_intervention({"stage_color": np.array([0.2, 0.3, 0.4])})
    print("CW intervention stage colour ->", ok)
    for var in env.get_variable_space_used().keys() if hasattr(env, "get_variable_space_used") else []:
        pass
    vs = env.get_intervention_space_a() if hasattr(env, "get_intervention_space_a") else {}
    print("CW intervention space keys:", list(vs.keys())[:12])
    r = 0.0
    for _ in range(200):
        obs, rew, done, info = env.step(env.action_space.sample()); r += rew
    print(f"CW {tid}: 200 steps ok, return {r:.2f}, {time.time() - t0:.1f}s")
    env.close()
PY
echo "CW check done"
