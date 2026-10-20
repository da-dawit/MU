"""A world model with ObjectWorld's interface, for the unit checks of thought experiments (check_probe.py) only: the
objects' kinds are known to it, and they react to fingertips by plain rules.
- A pressing fingertip pushes an object along the press.
- Two fingertips pressing from opposite sides pinch it, and it follows them.
- A constrained object moves only along its axis.
- A heavy one can be pushed but not lifted.
- A fixed one never moves.
- An unsupported, unpinched object falls.
- A moving object carries what rests on it and pushes what it runs into."""
from __future__ import annotations

import torch

from step1.external.cw_objworld import box_sdf

TIP_R = 0.010


class ToyPhysics:
    K = 2

    def __init__(self, kinds, axes=None):
        self.kinds = list(kinds); self.axes = axes or {}

    def __call__(self, mov, fix, tips, cmd):
        B, N = mov.shape[:2]
        c = cmd.view(B, 3, 3).clamp(-0.02, 0.02)
        sd, nrm = box_sdf(tips[:, :, None].expand(B, 3, N, 3), mov[:, None].expand(B, 3, N, mov.shape[-1]))
        touch = (sd - TIP_R) < 0.004
        own = torch.zeros(B, N, 3); pinched = torch.zeros(B, N, dtype=torch.bool)
        for n in range(N):
            nn_ = nrm[:, :, n]; inward = -(c * nn_).sum(-1)
            press = touch[:, :, n] & (inward > 1e-4)
            opp = torch.zeros(B, dtype=torch.bool)
            for i in range(3):
                for j in range(i + 1, 3):
                    opp |= press[:, i] & press[:, j] & ((nn_[:, i] * nn_[:, j]).sum(-1) < -0.5)
            k = press.sum(1, keepdim=True).clamp_min(1)
            follow = (c * press[..., None]).sum(1) / k                                  # pinched: follow the hand
            push = ((-nn_) * inward[..., None] * press[..., None]).sum(1) / k            # pushed: along the press
            d = torch.where(opp[:, None], follow, push)
            kind = self.kinds[n]
            if kind == "fixed":
                d = torch.zeros_like(d)
            elif kind == "constrained":
                a = torch.tensor([*self.axes[n], 0.0]); d = (d @ a)[:, None] * a
            elif kind == "heavy":
                d = torch.cat([d[:, 0:2], d[:, 2:3].clamp(max=0.0)], -1)
            own[:, n] = d; pinched[:, n] = opp
        pos, half = mov[..., 3:6], mov[..., 0:3] / 2
        total = own.clone()
        for n in range(N):                       # carried: whatever rests on a moving object moves with it
            for m in range(N):
                if m == n:
                    continue
                rests = ((pos[:, m, 2] - half[:, m, 2]) - (pos[:, n, 2] + half[:, n, 2])).abs() < 0.003
                over = ((pos[:, m, 0:2] - pos[:, n, 0:2]).abs() < (half[:, m, 0:2] + half[:, n, 0:2])).all(-1)
                total[:, m, 0:2] += torch.where((rests & over)[:, None], own[:, n, 0:2], torch.zeros_like(own[:, n, 0:2]))
        for n in range(N):                       # pushed: a moving object pushes what it runs into
            new = pos[:, n] + total[:, n]
            for m in range(N):
                if m == n or self.kinds[m] == "fixed":
                    continue
                gap = (new - pos[:, m]).abs() - (half[:, n] + half[:, m])
                hit = (gap < -0.001).all(-1) & (total[:, n].norm(dim=-1) > 1e-4)
                if hit.any():
                    d = total[:, n].clone(); d[:, 2] = 0
                    if self.kinds[m] == "constrained":
                        a = torch.tensor([*self.axes[m], 0.0]); d = (d @ a)[:, None] * a
                    total[:, m] = torch.where(hit[:, None], d, total[:, m])
        for m in range(N):                       # gravity: what nothing holds up falls
            bottom = pos[:, m, 2] - half[:, m, 2]; support = torch.zeros(B)
            for n in range(N):
                if n == m:
                    continue
                top = pos[:, n, 2] + half[:, n, 2]
                over = ((pos[:, m, 0:2] - pos[:, n, 0:2]).abs() < (half[:, m, 0:2] + half[:, n, 0:2])).all(-1)
                below = top <= bottom + 0.003
                support = torch.where(over & below, torch.maximum(support, top), support)
            fall = (bottom - support).clamp_min(0)
            drop = torch.where(pinched[:, m] | (fall < 0.002) | torch.tensor(self.kinds[m] == "fixed"),
                               torch.zeros(B), -fall.clamp(max=0.02))
            total[:, m, 2] += drop
        out = torch.zeros(B, N, 12); out[..., 0:3] = total
        return out[None].expand(self.K, B, N, 12)
