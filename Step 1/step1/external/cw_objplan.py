"""Planning on the object-centric world model (ADR-E54, item 1): CEM over fingertip commands, for any number of objects
and goals, with no task-specific shaping.

  goal_cost(pos, goals)    the best one-to-one match of goals to movable objects (CausalWorld scores any block in any
                           goal box), summed distance; (B, N, 3), (B, G, 3) -> (B,)
  plan(wm, mov, fix, tips, goals)  -> the first fingertip command (B, 9) and the plan's cost

The cost of an imagined future: the goals' match at its end and along the way, plus reaching: the hand's distance to the
object the match says must travel furthest ("reach for what must move"), which carries a far hand to contact. The hand
is kinematic here (the fingertips go where commanded, at most step_max a step); MU's learned body model replaces it.
w_reach 2 (OBS 5.151): at 0.5 the plan exploited the model where play never was (the hand far from every object) and
moved away, scoring 0 on pushing's P0; at 2 the hand reaches first and the block gets home (4 worlds: 0.57; at 5: 0.64).
Set once on pushing's P0 and kept for every task.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch

from step1.external.cw_objworld import POS, step_objects


def _assignments(N, G):
    return torch.as_tensor(list(itertools.permutations(range(N), G)), dtype=torch.long)    # (A, G)


def _greedy(dist):
    """A one-to-one match by repeatedly taking the closest free (goal, object) pair: dist (B, G, N) -> (B, G)."""
    B, G, N = dist.shape
    d = dist.clone(); match = torch.zeros(B, G, dtype=torch.long, device=dist.device); rows = torch.arange(B, device=dist.device)
    for _ in range(G):
        k = d.flatten(1).argmin(1); g, o = k // N, k % N
        match[rows, g] = o
        d[rows, g, :] = float("inf"); d[rows, :, o] = float("inf")
    return match


def goal_cost(pos, goals, return_match=False, exact_max=720):
    """pos (B, N, 3) movable objects, goals (B, G, 3), G <= N: the least summed distance over one-to-one matches
    (exact over every match while there are at most exact_max of them; greedy beyond: towers, creative stacks)."""
    B, N, _ = pos.shape; G = goals.shape[1]
    dist = (pos[:, None, :, :] - goals[:, :, None, :]).norm(dim=-1)                          # (B, G, N)
    if math.perm(N, G) <= exact_max:
        A = _assignments(N, G).to(pos.device)                                               # (A, G)
        tot = dist[:, torch.arange(G, device=pos.device)[None, :], A].sum(-1)                # (B, A)
        best, k = tot.min(-1); match = A[k]
    else:
        match = _greedy(dist); best = dist.gather(-1, match[..., None]).squeeze(-1).sum(-1)
    if return_match:
        return best, match, dist                                                             # (B,), (B, G), (B, G, N)
    return best


def plan(wm, mov, fix, tips, goals, H=6, N=256, iters=4, elite=25, step_max=0.02, w_path=0.3, w_reach=2.0,
         rng=None):
    """CEM over H fingertip commands (the three fingertips move together plus a little apart). Returns the first
    command (B, 9) and the best plan's cost (B,). mov (B, n, 16), fix (B, m, 10), tips (B, 3, 3), goals (B, G, 3)."""
    B = mov.shape[0]; dev = mov.device
    g = torch.Generator(device="cpu").manual_seed(int(rng.integers(1 << 30)) if rng is not None else 0)
    mean = torch.zeros(B, H, 9, device=dev); std = torch.full((B, H, 9), step_max * 0.6, device=dev)
    with torch.no_grad():
        for _ in range(iters):
            eps = torch.randn(B, N, H, 9, generator=g).to(dev)
            moves = (mean[:, None] + std[:, None] * eps).clamp(-step_max, step_max)            # (B, N, H, 9)
            m = mov[:, None].expand(B, N, *mov.shape[1:]).reshape(B * N, *mov.shape[1:])
            f = fix[:, None].expand(B, N, *fix.shape[1:]).reshape(B * N, *fix.shape[1:])
            t = tips[:, None].expand(B, N, 3, 3).reshape(B * N, 3, 3)
            gl = goals[:, None].expand(B, N, *goals.shape[1:]).reshape(B * N, *goals.shape[1:])
            path = torch.zeros(B * N, device=dev)
            for h in range(H):
                c = moves[:, :, h].reshape(B * N, 9)
                m = step_objects(m, wm(m, f, t, c).mean(0))
                t = t + c.view(-1, 3, 3)
                path = path + goal_cost(m[..., POS], gl) / H
            end, mt, dist = goal_cost(m[..., POS], gl, return_match=True)
            far = dist.gather(-1, mt[..., None]).squeeze(-1).argmax(-1)                     # the goal furthest from its block
            who = mt.gather(-1, far[:, None]).squeeze(-1)                                     # ... and that block
            hand = t.mean(1)                                                                  # (B N, 3)
            reach = (hand - m[torch.arange(B * N, device=dev), who, POS.start:POS.stop]).norm(dim=-1)
            cost = (end + w_path * path + w_reach * reach).view(B, N)
            el = cost.topk(elite, dim=1, largest=False).indices
            em = torch.gather(moves, 1, el[:, :, None, None].expand(B, elite, H, 9))
            mean, std = em.mean(1), em.std(1).clamp_min(1e-4)
            best = cost.gather(1, el[:, :1]).squeeze(1)
    return mean[:, 0], best
