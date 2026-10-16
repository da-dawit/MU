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

Core knowledge of objects, for the imagined hand (OBS 5.152): with the hand imagined kinematic, a plan could put the
fingertips inside a block, and reaching for a block's centre then paid best by plunging into it. Reality stops the tips
on its top, so the hand hovered there, and a more accurate world model (one that imagined less motion) made this the
plan every time. Two options fix it, from what an infant knows of objects (Spelke):
  solid=True     imagined fingertips cannot enter an object: after every imagined step each tip is put back out to the
                 surface of any box it entered (size and orientation from perception; the tip's own radius r_tip)
  reach="surface" reaching is getting the nearest fingertip to the object's surface (0 at contact), not the hand's
                 centre to the object's centre; reach="hand": every fingertip to it (the mean gap), the whole hand about
                 the object; reach="beside": every fingertip to its spot beside the object at the object's own height
                 (where a squeeze can lift it: "hand" put the tips on a cube's top edges, and they slid off)
  synergy=True   a hand synergy: every tip moves by a common command plus a closing one (toward the hand's centre,
                 horizontally) plus a small residual of its own, so a squeeze is one number of the search
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch

from step1.external.cw_objworld import POS, Q, SZ, step_objects, _rotate, box_sdf    # noqa: F401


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


def solid(tips, objs, r):
    """Fingertips (B, 3, 3) put back out of the boxes objs (B, K, >= 10) they entered, to a distance r (their radius)
    from the surface; each box in turn."""
    for k in range(objs.shape[1]):
        sd, n = box_sdf(tips, objs[:, k:k + 1].expand(-1, tips.shape[1], -1))
        tips = tips + (r - sd).clamp_min(0)[..., None] * n
    return tips


def beside(obj, tips, r):
    """Each fingertip's spot beside the box obj (B, >= 10), at the box's own height, its radius r off the face it faces
    (horizontally from the box's centre toward the tip; the play's gathering spot, collect_objects5): (B, 3, 3)."""
    c, half, q = obj[:, POS], obj[:, SZ] / 2, obj[:, Q] / obj[:, Q].norm(dim=-1, keepdim=True).clamp_min(1e-8)
    v = tips - c[:, None]; v = torch.cat([v[..., 0:2], torch.zeros_like(v[..., 2:3])], -1)
    u = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    ul = _rotate(q[:, None].expand(-1, tips.shape[1], -1), u, inverse=True)                # u in the box's frame
    out = (half[:, None] / ul.abs().clamp_min(1e-6)).min(-1).values                         # where u leaves the box
    spot = c[:, None] + u * (out + r)[..., None]
    return torch.cat([spot[..., 0:2], c[:, None, 2:3].expand(-1, tips.shape[1], 1)], -1)


def plan(wm, mov, fix, tips, goals, H=6, N=256, iters=4, elite=25, step_max=0.02, w_path=0.3, w_reach=2.0,
         rng=None, solid_tips=False, reach="centre", synergy=False, r_tip=0.01, hand=None, members="mean"):
    """CEM over H fingertip commands. Returns the first command (B, 9) and the best plan's cost (B,). mov (B, n, 16),
    fix (B, m, 10), tips (B, 3, 3), goals (B, G, 3). solid_tips, reach, synergy, r_tip: see the module's docstring.
    hand: a learned body (cw_objworld.HandWorld): the imagined fingertips move as it predicts, not as commanded.
    members: "mean" imagines with the members' mean change at every step; "each" imagines every plan once per member
    (its own trajectory) and scores the plan by the mean cost (PETS; where members disagree whether a push makes
    contact, their mean is half a push, which no world does)."""
    B = mov.shape[0]; dev = mov.device
    g = torch.Generator(device="cpu").manual_seed(int(rng.integers(1 << 30)) if rng is not None else 0)
    D = 13 if synergy else 9                                 # synergy: common (3), closing (1), each tip's own (9)
    sd0 = torch.full((D,), step_max * 0.6, device=dev)
    if synergy:
        sd0[4:] = step_max * 0.2
        u = tips.mean(1, keepdim=True) - tips; u[..., 2] = 0                            # toward the hand's centre
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6)                            # (B, 3, 3)

    def command(x, uu):                                       # x (b, D) -> fingertip commands (b, 9)
        if not synergy:
            return x.clamp(-step_max, step_max)
        c = x[:, None, 0:3] + x[:, 3:4, None] * uu + x[:, 4:].view(-1, 3, 3)
        return c.reshape(-1, 9).clamp(-step_max, step_max)

    mean = torch.zeros(B, H, D, device=dev); std = sd0.expand(B, H, D).clone()
    with torch.no_grad():
        for _ in range(iters):
            eps = torch.randn(B, N, H, D, generator=g).to(dev)
            xs = (mean[:, None] + std[:, None] * eps).clamp(-step_max, step_max)            # (B, N, H, D)
            E = wm.K if members == "each" else 1               # imagined trajectories per plan
            BNE = E * B * N
            rep = lambda x: x[None, :, None].expand(E, B, N, *x.shape[1:]).reshape(BNE, *x.shape[1:])
            m, f, t, gl = rep(mov), rep(fix), rep(tips), rep(goals)
            uu = rep(u) if synergy else None
            path = torch.zeros(BNE, device=dev)
            each = lambda x: x.view(E, B * N, *x.shape[1:])
            for h in range(H):
                c = command(xs[:, :, h].reshape(B * N, D).repeat(E, 1), uu)
                if E == 1:
                    dm = wm(m, f, t, c).mean(0)
                    dt = hand(m, f, t, c).mean(0) if hand is not None else c.view(-1, 3, 3)  # both from the same state
                else:
                    dm = wm.forward_each(each(m), each(f), each(t), each(c)).reshape(BNE, *m.shape[1:-1], 12)
                    dt = (hand.forward_each(each(m), each(f), each(t), each(c)).reshape(BNE, 3, 3) if hand is not None
                          else c.view(-1, 3, 3))
                m = step_objects(m, dm)
                t = t + dt
                if solid_tips:                                # the tips stop at the faces of what they touch
                    t = solid(t, m, r_tip)
                    if f.shape[1]:
                        t = solid(t, f, r_tip)
                path = path + goal_cost(m[..., POS], gl) / H
            end, mt, dist = goal_cost(m[..., POS], gl, return_match=True)
            far = dist.gather(-1, mt[..., None]).squeeze(-1).argmax(-1)                     # the goal furthest from its block
            who = mt.gather(-1, far[:, None]).squeeze(-1)                                     # ... and that block
            blk = m[torch.arange(BNE, device=dev), who]                                       # (E B N, 16)
            if reach in ("surface", "hand"):                  # the nearest fingertip (or every one: the whole hand)
                sd, _ = box_sdf(t, blk[:, None].expand(-1, 3, -1))                          # to the block's surface
                gap = (sd - r_tip).clamp_min(0)
                reach_d = gap.min(-1).values if reach == "surface" else gap.mean(-1)
            elif reach == "beside":                           # every fingertip to its spot beside the block, at the
                reach_d = (t - beside(blk, t, r_tip)).norm(dim=-1).mean(-1)                 # block's own height
            else:                                             # the hand's centre to the block's centre
                reach_d = (t.mean(1) - blk[:, POS]).norm(dim=-1)
            cost = (end + w_path * path + w_reach * reach_d).view(E, B, N).mean(0)          # the mean over members
            el = cost.topk(elite, dim=1, largest=False).indices
            ex = torch.gather(xs, 1, el[:, :, None, None].expand(B, elite, H, D))
            mean, std = ex.mean(1), ex.std(1).clamp_min(1e-4)
            best = cost.gather(1, el[:, :1]).squeeze(1)
    return command(mean[:, 0], u if synergy else None), best
