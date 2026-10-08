"""MU-Bench as a standard Gymnasium environment, so that standard RL libraries (Stable-Baselines3) run on it unchanged
(OBS 5.69: reviewers can check our baselines against the de-facto standard implementations).

One EPISODE = one object of a stream (the same streams every MU-Bench agent meets). Up to K attempts.
  observation (float32, 8 + 2 + 7 + 4 + 2 = 23): the appearance (8: shape, colour, size); attempts used / K and whether the
               object was felt (probed); the last action level as one-hot over FORCES (7); the last outcome one-hot (4:
               none / slipped / held / broke); the felt reading (heft) of the probe and of the last attempt
  action       discrete (PPO): 0 = feel it first (the gentle probe, once per object), 1..7 = act at FORCES[i - 1]
               continuous (TD3, `continuous=True`): a[0] in [-1, 1] -> level 3 * 10^((a[0] + 1) / 2) (3..30, log scale);
               a[1] > 0 -> feel it first (if not felt yet)
  reward       +1 when held; -0.05 per attempt, -0.03 per probe (the MU-Bench score, as every agent is scored)
  termination  held, broke, or K attempts
The environment records every finished object (success, broke, attempts, probes, first try, family) in `self.rows`, in
stream order: the online learning curve, exactly as for the other agents.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .mu2 import FORCES, PROBE, outcome

ATTEMPT_COST, PROBE_COST = 0.05, 0.03


class MUBenchGym(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, env, objects, K: int = 4, continuous: bool = False, loop: bool = False):
        super().__init__()
        self.env, self.objects, self.K, self.continuous, self.loop = env, list(objects), K, continuous, loop
        self.observation_space = spaces.Box(-np.inf, np.inf, (23,), np.float32)
        self.action_space = (spaces.Box(-1.0, 1.0, (2,), np.float32) if continuous else spaces.Discrete(1 + len(FORCES)))
        self.i = -1; self.rows = []; self.exhausted = False

    # ------------------------------------------------------------------ helpers
    def _obs(self):
        o = np.zeros(23, np.float32)
        o[:8] = self.app
        o[8] = self.attempts / self.K; o[9] = float(self.probed)
        if self.last_level is not None:
            o[10 + self.last_level] = 1.0
        o[17 + {"none": 0, "slip": 1, "held": 2, "broke": 3}[self.last_out]] = 1.0
        o[21] = self.probe_heft; o[22] = self.last_heft
        return o

    def _finish(self, success, broke):
        self.rows.append(dict(family=self.obj.family, success=int(success), broke=int(broke), attempts=self.attempts,
                              probes=int(self.probed), first_try=self.first_try,
                              trail=list(self.trail)))

    # ------------------------------------------------------------------ gymnasium API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:                                            # an explicit seed restarts the stream (Gymnasium's
            self.i = -1; self.rows = []; self.exhausted = False         # determinism contract; only at the very start)
        self.i += 1
        if self.i >= len(self.objects):
            if not self.loop:
                self.exhausted = True
            self.i = self.i % len(self.objects)
        self.obj = self.objects[self.i]
        self.app = np.asarray(self.env.reset(self.obj), np.float32)
        self.attempts = 0; self.probed = False; self.last_level = None; self.last_out = "none"
        self.probe_heft = 0.0; self.last_heft = 0.0; self.first_try = None; self.trail = []
        return self._obs(), {}

    def _act(self):
        """Decode the current action into ('probe', None) or ('grasp', level index)."""
        a = self._a
        if self.continuous:
            if a[1] > 0 and not self.probed:
                return "probe", None
            F = 3.0 * 10 ** ((float(np.clip(a[0], -1, 1)) + 1.0) / 2.0)
            return "grasp", F
        if int(a) == 0:
            return ("probe", None) if not self.probed else ("grasp", float(FORCES[0]))
        return "grasp", float(FORCES[int(a) - 1])

    def step(self, action):
        self._a = action
        kind, F = self._act()
        self.env.reset(self.obj)
        if kind == "probe":
            felt = self.env.probe(**PROBE) if hasattr(self.env, "probe") else self.env.attempt(**PROBE)
            self.probed = True; self.probe_heft = float(felt["heft"])
            out = "broke" if felt["broke"] else ("held" if felt.get("airborne", 0) else "slip")
            self.trail.append(dict(kind="probe", F=None, out=out))
            if felt["broke"]:                                           # a probe can crush the most fragile things
                self._finish(False, True)
                return self._obs(), -PROBE_COST, True, False, {}
            return self._obs(), -PROBE_COST, False, False, {}
        felt = self.env.attempt(F, 0.3)
        out = outcome(felt); self.attempts += 1
        self.last_level = int(np.argmin(np.abs(FORCES - F))); self.last_out = out; self.last_heft = float(felt["heft"])
        self.trail.append(dict(kind="grasp", F=float(F), out=out))
        if self.first_try is None:
            self.first_try = out
        r = -ATTEMPT_COST + (1.0 if out == "held" else 0.0)
        done = out in ("held", "broke") or self.attempts >= self.K
        if done:
            self._finish(out == "held", out == "broke")
        return self._obs(), r, done, False, {}
