"""A toy world for MU-3's unit checks (check_think, check_mind3): kinematic fingertips and one block that moves only
while two touching tips press it from roughly opposite faces; otherwise it rests on the floor."""
from __future__ import annotations

import math
import numpy as np
import torch

from step1.external import cw_think as TK
from step1.external import cw_objworld as OW

HOME = np.array([[-0.059, 0.159, 0.056], [0.167, -0.028, 0.056], [-0.108, -0.131, 0.056]], np.float32)   # at rest
WALL = np.array([[0.5, 0.015, 0.065, 0, 0, 0.0325, 0, 0, 0, 1]], np.float32)                       # a 6.5 cm wall
NOFIX = np.zeros((0, 10), np.float32)


def pinch_episode():
    """One felt lift: two fingers on opposite faces, a little above the middle."""
    return TK.Episode(face=np.array([-1, 0, 2]), lat=np.zeros(3), hfrac=np.array([0.0, 0.2, 0.2]),
                      touching=np.array([False, True, True]), depth=0.01, rate=0.004, size=np.array([0.065] * 3),
                      rise=0.12, held=80, source="toy")


def gbox(x, y, z_, s=0.065):
    return np.array([s, s, s, x, y, z_, 0, 0, 0, 1], np.float32)


def cube(x, y, z_, s=0.065):
    return np.array([s, s, s, x, y, z_, 0, 0, 0, 1] + [0] * 6, np.float32)


def cube_at(x, y, yaw_):
    b = np.zeros(16, np.float32); b[0:3] = 0.065; b[3:6] = [x, y, 0.0325]
    b[6:10] = [0, 0, math.sin(yaw_ / 2), math.cos(yaw_ / 2)]; return b


class Pinch:
    """Kinematic tips (at most STEP a step, never inside the block); the block moves with the tips while two touching
    tips press from roughly opposite faces, otherwise it rests on the floor. sag > 0: a heavy block; while it is
    pinched the hand falls short of its targets by sag a step (position control under a load: the hand moves by
    what its lead exceeds the load's sag), so a held block sinks unless the lead holds its weight.
    grip_need > 0: a slippery block; a pinch holds it only while both fingertips press at least this deep into it.
    grip_high > 0: a top-heavy block; a pinch holds it only at least this share of its half-height above its centre.
    size may be one number (a cube) or three."""

    def __init__(self, B, start, size=0.065, yaw=0.0, sag=0.0, grip_need=0.0, grip_high=0.0):
        self.B, self.sag, self.grip_need, self.grip_high = B, sag, grip_need, grip_high
        self.size = np.broadcast_to(np.asarray(size, np.float32), (3,)).copy(); self.s = float(self.size[2])
        self.blk = torch.zeros(B, 16); self.blk[:, 0:3] = torch.as_tensor(self.size); self.blk[:, 3:6] = torch.as_tensor(start)
        self.blk[:, 8] = math.sin(yaw / 2); self.blk[:, 9] = math.cos(yaw / 2)
        self.tips = torch.as_tensor(HOME)[None].repeat(B, 1, 1)

    def step(self, targets):
        tg = torch.as_tensor(np.asarray(targets, np.float32)).view(self.B, 3, 3)
        want = self.tips + torch.clamp(tg - self.tips, -TK.STEP, TK.STEP)
        sd, nrm = OW.box_sdf(self.tips, self.blk[:, None].expand(-1, 3, -1))
        touch = (sd - TK.TIP_R) < 0.003
        tsd, _ = OW.box_sdf(tg, self.blk[:, None].expand(-1, 3, -1))
        press = touch & (tsd < TK.TIP_R - self.grip_need)            # slippery: only a deep press holds
        if self.grip_high:                                              # top-heavy: only a high pinch holds
            rel = (self.tips[..., 2] - self.blk[:, None, 5]) / (self.blk[:, None, 2] / 2)
            press = press & (rel >= self.grip_high)
        opp = torch.zeros(self.B, dtype=torch.bool)
        for i in range(3):
            for j in range(i + 1, 3):
                opp |= press[:, i] & press[:, j] & ((nrm[:, i] * nrm[:, j]).sum(-1) < -0.5)
        if self.sag:                                       # the load pulls the hand down while it bears the block:
            dz = want[..., 2] - self.tips[..., 2]          # lifting it, or holding it off the floor
            borne = (self.blk[:, 5] > self.s / 2 + 1e-4)[:, None]
            dz2 = torch.where(borne | (dz > 0), dz - self.sag, dz)
            dz2 = torch.where(~borne & (dz >= 0), dz2.clamp_min(0.0), dz2)          # too weak to lift: it stays put
            want[..., 2] = torch.where(opp[:, None], self.tips[..., 2] + dz2, want[..., 2])
        mv = ((want - self.tips) * press[..., None]).sum(1) / press.sum(1, keepdim=True).clamp_min(1)
        self.blk[:, 3:6] = torch.where(opp[:, None], self.blk[:, 3:6] + mv, self.blk[:, 3:6])
        self.blk[:, 5] = torch.where(opp, self.blk[:, 5].clamp_min(self.s / 2), torch.full_like(self.blk[:, 5], self.s / 2))
        from step1.external.cw_objplan import solid
        self.tips = solid(want, self.blk[:, None], TK.TIP_R)

    def ob(self, goal, fix):
        return dict(movable=self.blk[:, None].numpy().copy(), fixed=np.repeat(fix[None], self.B, 0),
                    goal=np.repeat(goal[None], self.B, 0), tips=self.tips.numpy().copy())
