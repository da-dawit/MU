#!/usr/bin/env bash
# Feasibility of Continual World on Meta-World v3 (Farama; https://github.com/Farama-Foundation/Metaworld; CW10 from
# https://github.com/awarelab/continual_world) for MU (OBS 5.69). Run ON the box in a SEPARATE venv (metaworld pins its
# own mujoco/gymnasium; the main venv must not change mid-batch). Prints what works; never fails the queue.
set -u
command -v uv >/dev/null || pip install -q uv
uv venv -q -p 3.12 /tmp/mw312 2>&1 | tail -1
uv pip install -q --python /tmp/mw312/bin/python metaworld packaging 2>&1 | tail -2   # packaging: undeclared by the gymnasium mujoco extras (OBS 5.70)
/tmp/mw312/bin/python - <<'PY' 2>&1 | tail -20
import time, numpy as np, gymnasium as gym
import metaworld
print("metaworld", getattr(metaworld, "__version__", "?"))
CW10 = ["hammer", "push-wall", "faucet-close", "push-back", "stick-pull", "handle-press-side", "push", "shelf-place",
        "window-close", "peg-unplug-side"]
for name in CW10:
    t0 = time.time()
    try:
        env = gym.make("Meta-World/MT1", env_name=f"{name}-v3", seed=0)
        obs, _ = env.reset(seed=0); r = 0.0
        for _ in range(200):
            obs, rew, term, trunc, info = env.step(env.action_space.sample()); r += rew
        print(f"MW {name}-v3: obs {obs.shape} act {env.action_space.shape} 200 steps ok, return {r:.1f}, success {info.get('success')}, {time.time() - t0:.1f}s")
        env.close()
    except Exception as e:
        print(f"MW {name}-v3: FAILED {type(e).__name__}: {e}")
PY
echo "MW check done"
