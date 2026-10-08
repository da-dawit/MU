"""Standard RL baselines from Stable-Baselines3 on MU-Bench (OBS 5.69): `sb3ppo` (PPO, discrete actions) and `sb3td3` (TD3,
continuous level + probe gate), through the Gymnasium wrapper `step1.mubench.gym_env.MUBenchGym`.

Same protocol as every MU-Bench agent: the agent TRAINS on the same online stream of objects the others live through (its
per-object outcomes are the online learning curve); frozen copies are scored on the fixed evaluation set after the first
n objects (the standard evaluation curve); after the stream it acts frozen (deterministic) on the test streams.
Hyperparameters: Stable-Baselines3 defaults, except PPO n_steps 2048 -> 256 (episodes are 1-6 steps, so at the default
PPO would update only ~4 times over a 3,000-object life) and TD3 Gaussian action noise 0.1 with learning_starts 100.

More standard learners (OBS 5.75), same protocol, defaults unless stated:
  sb3sac   SAC (Haarnoja et al. 2018), continuous like TD3; learning_starts 100.
  sb3dqn   DQN (Mnih et al. 2015), discrete; learning_starts 100, train_freq 1, target update every 500 steps, and epsilon
           1.0 -> 0.05 over the first 1,000 steps (about 500 objects). The default schedule spans 10% of the step budget,
           which here (a budget set by objects) would leave DQN exploring at epsilon ~0.7 at the end of the life.
  sb3a2c   A2C (Mnih et al. 2016), discrete.
  sb3rppo  recurrent PPO (sb3-contrib; LSTM policy, n_steps 256 as our PPO): the standard library's recurrent agent; its
           memory spans one object, like RL²'s.
"""
from __future__ import annotations

import numpy as np
from stable_baselines3 import A2C, DQN, PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise

from step1.mubench.gym_env import MUBenchGym

EVAL_AT = (25, 50, 100, 200, 300, 500, 1000, 2000, 3000)
SB3_KINDS = ("sb3ppo", "sb3td3", "sb3sac", "sb3dqn", "sb3a2c", "sb3rppo")


def rollout(model, env_cls, seed, objects, K, continuous):
    """Frozen, deterministic: the rows of every object (with trails), as run_stream returns them."""
    g = MUBenchGym(env_cls(seed + 777), objects, K=K, continuous=continuous)
    o, _ = g.reset(); state, start = None, np.ones((1,), dtype=bool)
    while True:
        a, state = model.predict(o, state=state, episode_start=start, deterministic=True)   # (a recurrent policy keeps
        start = np.zeros((1,), dtype=bool)                                                 #  its state within an object)
        o, r, done, trunc, _ = g.step(a)
        if done:
            if len(g.rows) >= len(objects):
                break
            o, _ = g.reset(); start = np.ones((1,), dtype=bool)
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
    """kind: one of SB3_KINDS. Returns (online rows, eval curve, {test stream: rows})."""
    cont = kind in ("sb3td3", "sb3sac")
    g = MUBenchGym(env_cls(seed), stream, K=K, continuous=cont)
    budget = 10 * len(stream) * (K + 2)
    if kind == "sb3td3":
        model = TD3("MlpPolicy", g, learning_starts=100, seed=seed, device="cpu", verbose=0,
                    action_noise=NormalActionNoise(np.zeros(2), 0.1 * np.ones(2)))
    elif kind == "sb3sac":
        model = SAC("MlpPolicy", g, learning_starts=100, seed=seed, device="cpu", verbose=0)
    elif kind == "sb3dqn":
        model = DQN("MlpPolicy", g, learning_starts=100, train_freq=1, target_update_interval=500,
                    exploration_initial_eps=1.0, exploration_final_eps=0.05, exploration_fraction=min(1.0, 1000 / budget),
                    seed=seed, device="cpu", verbose=0)
    elif kind == "sb3a2c":
        model = A2C("MlpPolicy", g, seed=seed, device="cpu", verbose=0)
    elif kind == "sb3rppo":
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO("MlpLstmPolicy", g, n_steps=256, seed=seed, device="cpu", verbose=0)
    else:
        model = PPO("MlpPolicy", g, n_steps=256, seed=seed, device="cpu", verbose=0)
    cb = _Stream(g, evalset, env_cls, seed, K, cont)
    model.learn(total_timesteps=budget, callback=cb)
    rows = g.rows[:len(stream)]
    out_tests = {k: rollout(model, env_cls, seed, objs, K, cont) for k, objs in tests.items()}
    return rows, cb.curve, out_tests
