"""Gymnasium single-env wrapper around the reference world (ADR-E16)."""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    gym = None

from ..config import WorldConfig, N_PLANES, BODY_DIM, N_ACTIONS
from .reference import ReferenceWorld

if gym is not None:
    class GridBodyEnv(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self, cfg: WorldConfig | None = None):
            self.cfg = cfg or WorldConfig()
            self.world = ReferenceWorld(self.cfg)
            G = self.cfg.grid
            self.observation_space = spaces.Dict({
                "planes": spaces.Box(0.0, 1.0, (N_PLANES, G, G), np.float32),
                "body": spaces.Box(0.0, 1.0, (BODY_DIM,), np.float32),
            })
            self.action_space = spaces.Discrete(N_ACTIONS)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            planes, body = self.world.reset(seed=seed)
            return {"planes": planes, "body": body}, {}

        def step(self, action):
            (planes, body), r, info = self.world.step(int(action))
            terminated = bool(info["terminal"])
            truncated = bool(info["truncated"])
            return {"planes": planes, "body": body}, float(r), terminated, truncated, info
