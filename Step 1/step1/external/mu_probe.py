"""Thought experiments (math/19 §2.2, ADR-E59): MU sees a scene's causal structure by asking its own small model of
reality "what if?". MU is Dawit Chun's idea.

  g = probe(wm, hand, mov, fix, tips)     # one world: mov (N, 16), fix (M, 10), tips (3, 3); wm, hand: learned models
  g.has("constrained", 2); g.axis[2]; g.has("supports", 0, 1); print(g.describe())

The innate repertoire is the kinds of experiment an infant runs on objects (Lederman & Klatzky 1987; core knowledge:
Spelke & Kinzler 2007). Every answer comes from the learned model, so no relation is designed:

| imagined experiment | relation it gives |
|---|---|
| push X from each of 8 directions | free(X), constrained(X) along an axis, fixed(X), moves_with(Y, X) |
| pinch X and lift | liftable(X), or unliftable(X): it can be pushed but will not come up |
| remove X | supports(X, Y): Y falls |
| hold X and move it into Y | tool(X, Y): Y moves |
| reach X's faces through the solids (core knowledge, no model) | reachable(X) |

All experiments of one world run as one batch, a few dozen rollouts of about ten steps each in the models.

`body` places the hand for each experiment. The default moves each fingertip on its own (the TriFinger). A robot
whose fingers move together (the Sawyer's pads) brings its own placement.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from step1.external.cw_objworld import box_sdf, step_objects
from step1.external.cw_objplan import solid

TIP_R = 0.010              # a fingertip's radius (cw_think)
STEP = 0.01                # how far the hand moves in each imagined step (m)
PUSH_STEPS, LIFT_STEPS, DROP_STEPS, TOOL_STEPS = 10, 10, 8, 12
MOVED = 0.25               # an object moved if it travelled this share of the hand's travel
LEVEL = 0.9                # constrained: this share of its motion's variance lies along one axis
FALL = 0.01                # an object fell if it sank this far (m)


def _yaw(q):
    return math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))


def _extent(obj, d):
    """How far an object's box reaches from its centre along horizontal direction d (2,)."""
    a = _yaw(obj[6:10]); ux, uy = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    return abs(float(d @ ux)) * obj[0] / 2 + abs(float(d @ uy)) * obj[1] / 2


@dataclass
class SceneGraph:
    """A scene's causal structure: relations between the n movable objects (indices), each with a strength in
    [0, 1], and each constrained object's axis of motion."""
    n: int
    rel: dict = field(default_factory=dict)          # (name, *objects) -> strength
    axis: dict = field(default_factory=dict)         # object -> unit axis (2,) on the table, (3,) on the Sawyer
    steps: int = 0                                   # imagined steps the thought experiments took

    def has(self, name, *objs, at_least=0.5):
        return self.rel.get((name, *objs), 0.0) >= at_least

    def names(self):
        return sorted({k[0] for k in self.rel})

    def counts(self):
        """How many relations of each kind (the cheap content vector for retrieval: MAC/FAC)."""
        out = {}
        for k, v in self.rel.items():
            if v >= 0.5:
                out[k[0]] = out.get(k[0], 0) + 1
        return out

    def describe(self, names=None):
        nm = (lambda i: names[i]) if names else (lambda i: f"object {i}")
        lines = []
        for k in sorted(self.rel):
            if self.rel[k] < 0.5:
                continue
            r, ob = k[0], k[1:]
            if r == "constrained":
                ax = self.axis[ob[0]]
                lines.append(f"{nm(ob[0])} moves only along (" + ", ".join(f"{v:+.2f}" for v in ax) + ")")
            elif r.startswith("goal_"):
                lines.append(f"{nm(ob[0])}'s goal is {r[5:].replace('_', ' ')}")
            elif r.startswith(("straight_", "over_")):
                lines.append(f"{nm(ob[0])}'s way {'straight' if r[0] == 's' else 'over'} to its goal is {r.split('_')[1]}")
            elif len(ob) == 1:
                lines.append(f"{nm(ob[0])} is {r.replace('_', ' ')}")
            elif r == "supports":
                lines.append(f"{nm(ob[0])} supports {nm(ob[1])}")
            elif r == "moves_with":
                lines.append(f"{nm(ob[0])} moves when {nm(ob[1])} is pushed")
            elif r == "tool":
                lines.append(f"{nm(ob[0])}, held, can push {nm(ob[1])}")
        return lines


class FingertipBody:
    """Where independent fingertips go for each experiment (the TriFinger, or any hand whose fingertips move alone)."""

    def __init__(self, park_z=0.30):
        self.park_z = park_z

    def park(self, tips):
        p = np.array(tips, np.float64).copy(); p[:, 2] = self.park_z
        return p

    def push(self, tips, obj, d):
        """One fingertip behind the object, on the side away from d, at its centre's height; the others parked."""
        p = self.park(tips); c = obj[3:6]
        p[0, 0:2] = c[0:2] - d * (_extent(obj, d) + TIP_R + 0.003); p[0, 2] = max(c[2], TIP_R + 0.002)
        return p

    def pinch(self, tips, obj):
        """Two fingertips on the object's opposite faces across its thinner side, above the middle; one parked."""
        p = self.park(tips); c = obj[3:6]; a = _yaw(obj[6:10])
        across = np.array([math.cos(a), math.sin(a)]) if obj[0] <= obj[1] else np.array([-math.sin(a), math.cos(a)])
        h = _extent(obj, across) + TIP_R
        z = c[2] + 0.3 * obj[2] / 2
        p[0] = [c[0] - across[0] * h, c[1] - across[1] * h, z]; p[1] = [c[0] + across[0] * h, c[1] + across[1] * h, z]
        inward = np.zeros((3, 3)); inward[0, 0:2] = across; inward[1, 0:2] = -across
        return p, inward


@torch.no_grad()
def _rollout(wm, hand, mov, fix, tips, move, inward, steps, squeeze=0.008):
    """Imagine `steps` steps for B experiments at once: each fingertip's target moves by move (B, 3, 3) a step, and
    pinching ones also press inward (B, 3, 3) by `squeeze`. Without a learned hand, fingertips are solid: they stop at
    the surfaces they press (with one, the hand model knows its fingers stop there). Returns the objects' positions
    over time (steps + 1, B, N, 3) and the final objects."""
    m, t = mov.clone(), tips.clone(); B = m.shape[0]
    path = [m[..., 3:6].clone()]
    for _ in range(steps):
        target = t + move + inward * squeeze
        cmd = (target - t).reshape(B, 9)
        dt = hand(m, fix, t, cmd).mean(0) if hand is not None else cmd.view(B, 3, 3)
        m = step_objects(m, wm(m, fix, t, cmd).mean(0)); t = t + dt
        if hand is None:
            t = solid(t, m, TIP_R)
        path.append(m[..., 3:6].clone())
    return torch.stack(path), m


def probe(wm, hand, mov, fix, tips, body=None, device="cpu", dirs=8):
    """The causal structure of one world (see the module's docstring). mov (N, 16), fix (M, 10), tips (3, 3) numpy."""
    body = body or FingertipBody()
    mov = np.asarray(mov, np.float64); fix = np.asarray(fix, np.float64); tips = np.asarray(tips, np.float64)
    N = len(mov); g = SceneGraph(N)
    if N == 0:
        return g
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    D = [np.array([math.cos(2 * math.pi * k / dirs), math.sin(2 * math.pi * k / dirs)]) for k in range(dirs)]
    # every experiment of this world, as one batch
    exps, M0, P0, MV, IN = [], [], [], [], []

    def add(kind, x, y, m_, p_, mv_, in_):
        exps.append((kind, x, y)); M0.append(m_); P0.append(p_); MV.append(mv_); IN.append(in_)
    zero = np.zeros((3, 3))
    for x in range(N):
        for k, d in enumerate(D):
            mv = np.zeros((3, 3)); mv[0, 0:2] = d * STEP
            add(("push", k), x, None, mov, body.push(tips, mov[x], d), mv, zero)
        p, inw = body.pinch(tips, mov[x]); mv = np.zeros((3, 3)); mv[0:2, 2] = STEP
        add(("lift",), x, None, mov, p, mv, inw)
        gone = mov.copy(); gone[x, 3:6] += np.array([10.0, 10.0, 0.0]); gone[x, 10:16] = 0
        add(("remove",), x, None, gone, body.park(tips), zero, zero)
        for y in range(N):
            if y == x:
                continue
            d = mov[y, 3:5] - mov[x, 3:5]
            if np.linalg.norm(d) < 1e-3:                      # one on top of the other: no way to push across
                continue
            d = d / np.linalg.norm(d)
            near = mov.copy()                     # imagine holding x just short of y, then pushing on toward it
            near[x, 3:5] = mov[y, 3:5] - d * (_extent(mov[x], d) + _extent(mov[y], d) + 0.02)
            near[x, 5] = max(mov[x, 5], mov[y, 5] - mov[y, 2] / 2 + mov[x, 2] / 2)
            p, inw = body.pinch(tips, near[x]); mv = np.zeros((3, 3)); mv[0:2, 0:2] = d * STEP
            add(("tool",), x, y, near, p, mv, inw)
    steps = max(PUSH_STEPS, LIFT_STEPS, DROP_STEPS, TOOL_STEPS)
    B = len(exps)
    path, _ = _rollout(wm, hand, T(np.stack(M0)), T(np.repeat(fix[None], B, 0)), T(np.stack(P0)), T(np.stack(MV)),
                       T(np.stack(IN)), steps)
    path = path.cpu().numpy()                                                  # (steps + 1, B, N, 3)
    disp = lambda b, n, s: path[s, b, n] - path[0, b, n]
    # push: free, constrained, fixed; moves_with
    for x in range(N):
        rows = [b for b, e in enumerate(exps) if e[0][0] == "push" and e[1] == x]
        L = PUSH_STEPS * STEP
        dx = np.stack([disp(b, x, PUSH_STEPS)[0:2] for b in rows])            # (dirs, 2)
        moved = np.linalg.norm(dx, axis=-1) > MOVED * L
        if not moved.any():
            g.rel[("fixed", x)] = float(1 - np.linalg.norm(dx, axis=-1).max() / L)
        else:
            v = dx[moved]; cov = v.T @ v / len(v); w, U = np.linalg.eigh(cov)
            share = float(w[-1] / max(w.sum(), 1e-12))
            if share > LEVEL:            # along one axis, however many pushes moved it (a door, caught, opens)
                g.rel[("constrained", x)] = share; g.axis[x] = U[:, -1] * np.sign(U[np.argmax(np.abs(U[:, -1])), -1])
            else:
                g.rel[("free", x)] = float(moved.mean())
        for y in range(N):
            if y != x:
                dy = max(np.linalg.norm(disp(b, y, PUSH_STEPS)) for b in rows)
                if dy > MOVED * L:
                    g.rel[("moves_with", y, x)] = float(min(1.0, dy / L))
    # lift: liftable or too heavy; remove: supports; tool
    for b, (kind, x, y) in enumerate(exps):
        if kind[0] == "lift":
            rise = disp(b, x, LIFT_STEPS)[2]
            if rise > 0.4 * LIFT_STEPS * STEP:
                g.rel[("liftable", x)] = float(min(1.0, rise / (LIFT_STEPS * STEP)))
            elif g.has("free", x) or g.has("constrained", x):
                g.rel[("unliftable", x)] = float(1 - max(rise, 0) / (LIFT_STEPS * STEP))
        elif kind[0] == "remove":
            for z in range(N):
                if z != x and disp(b, z, DROP_STEPS)[2] < -FALL:
                    g.rel[("supports", x, z)] = float(min(1.0, -disp(b, z, DROP_STEPS)[2] / 0.03))
        elif kind[0] == "tool":                           # a tool moves with the hand, and what it meets moves on
            d = mov[y, 3:5] - mov[x, 3:5]; d = d / max(np.linalg.norm(d), 1e-9)
            held = float(disp(b, x, TOOL_STEPS)[0:2] @ d); along = float(disp(b, y, TOOL_STEPS)[0:2] @ d)
            if held > MOVED * TOOL_STEPS * STEP and along > MOVED * TOOL_STEPS * STEP:
                g.rel[("tool", x, y)] = float(min(1.0, along / (TOOL_STEPS * STEP)))
    return g
