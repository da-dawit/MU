"""The parent on CausalWorld (OBS 5.98; IDEA.md's first pillar): a grown MU raises a fresh child.

The parent knows from its own life what makes a world hard (how far the cube must travel, how much it must turn, its
size, which body the fingers are). It watches how the child is doing (its successes and its frustration, the child's
own felt signal) and sets up the child's next practice worlds a little beyond what the child can do: CausalWorld's own
intervention protocols, drawn many times, with the parent choosing among the draws. It never hands over its model, its
memories or its plans; it only chooses the worlds the child meets (it induces, it does not copy).
"""
from __future__ import annotations

import numpy as np

from step1.external.cw_mu import CPOS, CQ, CSIZE, GPOS, GQ


def _yaw(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def world_features(O, own_body):
    """What makes a world hard, from the first observation: travel (xy and height), turn (folded to the cube's quarter
    turns), the cube's size, the robot's own body (1) or light fingers (0)."""
    d = O[:, GPOS] - O[:, CPOS]
    turn = np.abs((_yaw(O[:, GQ]) - _yaw(O[:, CQ]) + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    return np.stack([np.linalg.norm(d[:, :2], axis=1), np.abs(d[:, 2]), turn, O[:, CSIZE][:, 0], own_body.astype(float)], 1)


class Parent:
    def __init__(self, feats, success, lam=1e-2):
        """Fit the parent's sense of difficulty (a logistic model of its own success) on its own episodes."""
        self.mu, self.sd = feats.mean(0), feats.std(0) + 1e-6
        X = np.c_[(feats - self.mu) / self.sd, np.ones(len(feats))]; y = np.clip(success, 0, 1)
        w = np.zeros(X.shape[1])
        for _ in range(500):                                   # Newton steps with a small ridge
            p = 1 / (1 + np.exp(-X @ w)); W = p * (1 - p) + 1e-6
            g = X.T @ (p - y) + lam * w; Hs = (X * W[:, None]).T @ X + lam * np.eye(len(w))
            step = np.linalg.solve(Hs, g); w -= step
            if np.abs(step).max() < 1e-8:
                break
        self.w = w; self.level = None

    def ease(self, feats):
        """How likely the parent itself would succeed in these worlds (higher = easier)."""
        X = np.c_[(feats - self.mu) / self.sd, np.ones(len(feats))]
        return 1 / (1 + np.exp(-X @ self.w))

    def watch(self, child_fs, child_jumps):
        """After an episode: how the child did (fractional success per robot) and how frustrated it was (jumps)."""
        s = float(np.mean(child_fs)); frus = float(np.mean(child_jumps))
        self.level = s if self.level is None else 0.7 * self.level + 0.3 * s
        self.frustrated = frus

    def choose(self, cand_feats, aim=0.5, comfort=0.2):
        """cand_feats (E, K, F): per robot, K candidate worlds. The child's success in a world is taken as the
        parent's ease raised to a power kappa >= 1 (kappa = 1: as able as the parent), kappa read from how the child
        has been doing on the worlds it met. The parent chooses the world where the child should succeed about `aim` of
        the time (a little beyond it: the zone of proximal development), more comfortably when the child was frustrated."""
        E, K, F = cand_feats.shape
        e = np.clip(self.ease(cand_feats.reshape(E * K, F)).reshape(E, K), 1e-4, 1 - 1e-4)
        level = 0.5 if self.level is None else float(np.clip(self.level, 0.01, 0.99))
        lo, hi = 1.0, 60.0                                        # mean(e^kappa) falls with kappa: bisect for the level
        if np.mean(e) > level:
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if np.mean(e ** mid) > level else (lo, mid)
        kappa = lo
        want = min(aim + comfort * min(getattr(self, "frustrated", 0.0), 1.0), 0.95)
        self.kappa = kappa
        return np.abs(e ** kappa - want).argmin(1)
