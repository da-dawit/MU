"""Held-out isomorphic families (IDEA §3.9, benchmark B3): same rules, new surface.
A wrapper around a BatchedWorld that transforms observations to the agent and actions back.
  plane_perm : permute the 5 observation planes
  recolor    : derange what food, hazards and walls look like (planes 1-3); the self (plane 0) and the never-seen
               plane (4) stay put. Food looks like a hazard, hazards like walls, walls like food (or the other
               derangement), so every appearance-based expectation is wrong (math/15 U1)
  action_perm: permute action ids (the body's last-action one-hot is re-expressed in agent space)
  mirror     : flip the grid left-right, swap left/right actions and left/right body sides
"""
from __future__ import annotations

import numpy as np
import torch

from ..config import N_ACTIONS, N_PLANES

_MIRROR_ACT = torch.tensor([0, 1, 2, 4, 3])            # left <-> right
_MIRROR_SIDES = [0, 1, 3, 2]                            # up, down, right, left  (side index swap 2<->3)


class TransformedWorld:
    def __init__(self, world, kind: str, seed: int = 0):
        self.world, self.kind = world, kind
        rng = np.random.default_rng(seed)
        self.B, self.G, self.num_envs, self.cfg = world.B, world.G, world.B, world.cfg
        if kind == "plane_perm":
            self.perm = torch.as_tensor(rng.permutation(N_PLANES))
        elif kind == "recolor":                       # observed plane i shows true plane perm[i]
            self.perm = torch.as_tensor([0, 2, 3, 1, 4] if seed % 2 == 0 else [0, 3, 1, 2, 4])
        elif kind == "action_perm":
            while True:
                p = rng.permutation(N_ACTIONS)
                if (p != np.arange(N_ACTIONS)).sum() >= 4:            # a real permutation, not near-identity
                    break
            self.perm = torch.as_tensor(p); self.inv = torch.argsort(self.perm)
        elif kind == "mirror":
            pass
        else:
            raise ValueError(kind)

    # --- observation to the agent
    def _obs(self, obs):
        planes, body = obs
        if self.kind in ("plane_perm", "recolor"):
            return planes[:, self.perm.to(planes.device)], body
        if self.kind == "action_perm":
            body = body.clone(); body[:, 13:18] = body[:, 13:18][:, self.perm.to(body.device)]   # o_a[i] = o_w[perm[i]]
            return planes, body
        if self.kind == "mirror":
            planes = torch.flip(planes, dims=[-1])
            body = body.clone()
            for base in (1, 5, 9):                                            # d, skin, warmth blocks
                body[:, base:base + 4] = body[:, base:base + 4][:, _MIRROR_SIDES]
            body[:, 13:18] = body[:, 13:18][:, _MIRROR_ACT]
            return planes, body
        return obs

    # --- action from the agent
    def _act(self, a):
        if self.kind == "action_perm":
            return self.perm.to(a.device)[a]
        if self.kind == "mirror":
            return _MIRROR_ACT.to(a.device)[a]
        return a

    def reset(self, seed=None):
        return self._obs(self.world.reset(seed))

    def step(self, actions):
        obs, r, info = self.world.step(self._act(actions))
        if "final_obs" in info:
            info["final_obs"] = self._obs(info["final_obs"])
        return self._obs(obs), r, info

    def observe(self, n):
        return self._obs(self.world.observe(n))

    @property
    def last_draws(self):
        return self.world.last_draws
