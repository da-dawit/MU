"""Standard RL baselines from Stable-Baselines3 on MU-Bench (OBS 5.69): `sb3ppo` (PPO, discrete actions) and `sb3td3` (TD3,
continuous level + probe gate), through the Gymnasium wrapper `step1.mubench.gym_env.MUBenchGym`.

Same protocol as every MU-Bench agent: the agent TRAINS on the same online stream of objects the others live through (its
per-object outcomes are the online learning curve); frozen copies are scored on the fixed evaluation set after the first
n objects (the standard evaluation curve); after the stream it acts frozen (deterministic) on the test streams.
Hyperparameters: Stable-Baselines3 defaults, except PPO n_steps 2048 -> 256 (episodes are 1-6 steps, so at the default
PPO would update only ~4 times over a 3,000-object life) and TD3 Gaussian action noise 0.1 with learning_starts 100.
"""
from __future__ import annotations

import numpy as np
from stable_baselines3 import PPO, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise

from step1.mubench.gym_env import MUBenchGym

EVAL_AT = (25, 50, 100, 200, 300, 500, 1000, 2000, 3000)


def rollout(model, env_cls, seed, objects, K, continuous):
    """Frozen, deterministic: the rows of every object (with trails), as run_stream returns them."""
    g = MUBenchGym(env_cls(seed + 777), objects, K=K, continuous=continuous)
    o, _ = g.reset()
    while True:
        a, _ = model.predict(o, deterministic=True)
        o, r, done, trunc, _ = g.step(a)
        if done:
            if len(g.rows) >= len(objects):
                break
            o, _ = g.reset()
    return g.rows


def score_rows(rows):
    return float(np.mean([r["success"] - 0.05 * r["attempts"] - 0.03 * r["probes"] for r in rows]))


class _Stream(BaseCallback):
    """Stop when the stream is used up; score a frozen copy at the evaluation checkpoints."""

    def __init__(self, g, evalset, env_cls, seed, K, continuous):
        super().__init__()
        self.g, self.evalset, self.env_cls, self.seed, self.K, self.cont = g, evalset, env_cls, seed, K, continuous
        self.curve, self.todo = {}, [n for n in EVAL_AT if n <= len(g.objects)]

    def _on_step(self):
        while self.todo and len(self.g.rows) >= self.todo[0]:
            n = self.todo.pop(0)
            if self.evalset is not None:
                rows = rollout(self.model, self.env_cls, self.seed, self.evalset, self.K, self.cont)
                self.curve[n] = dict(score=score_rows(rows), first_try_held=float(np.mean([r["first_try"] == "held" for r in rows])),
                                     broke=float(np.mean([r["broke"] for r in rows])))
        return len(self.g.rows) < len(self.g.objects)


def run_sb3(kind, env_cls, seed, stream, evalset, tests, K=4):
    """kind: 'sb3ppo' or 'sb3td3'. Returns (online rows, eval curve, {test stream: rows})."""
    cont = kind == "sb3td3"
    g = MUBenchGym(env_cls(seed), stream, K=K, continuous=cont)
    if cont:
        model = TD3("MlpPolicy", g, learning_starts=100, seed=seed, device="cpu", verbose=0,
                    action_noise=NormalActionNoise(np.zeros(2), 0.1 * np.ones(2)))
    else:
        model = PPO("MlpPolicy", g, n_steps=256, seed=seed, device="cpu", verbose=0)
    cb = _Stream(g, evalset, env_cls, seed, K, cont)
    model.learn(total_timesteps=10 * len(stream) * (K + 2), callback=cb)
    rows = g.rows[:len(stream)]
    out_tests = {k: rollout(model, env_cls, seed, objs, K, cont) for k, objs in tests.items()}
    return rows, cb.curve, out_tests
