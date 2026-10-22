"""Thought experiments in MU's learned models on the Sawyer (math/19 §2.2; ADR-E64). MU is Dawit Chun's idea.

  g, sure, steps = probe_learned(wm, hw, mov, tips) # mw_probe.probe_world's experiments, imagined by the models
  arm = ImaginedArm(wm, hw, mov, tips, goals)      # E imagined copies of the scene, for longer imagined acts

On the box, MU's world and hand models (cw_objworld's ObjectWorld and HandWorld, trained on its own record:
mw_record, collect_mw.py) answer the thought experiments instead of the simulator:
- the hand moves as HandWorld predicts for the command (mw_record.command);
- the objects move as ObjectWorld predicts;
- touch is where a pad comes within a few millimetres of a thing's felt box (cw_objworld.box_sdf);
- the hand's opening is the pads' distance apart.
The probes are short, local pokes with the hand imagined in place (just behind the thing, or the pads around it), 15
steps each, as CausalWorld's probes are (mu_probe): a long imagined approach compounds the models' errors and touches
nothing until its end. The same rules read the outcome (mw_probe: moved, one axis or more, lifted or not), so the scene
graph from imagination is the same kind of thing as the one from the simulator. A member whose prediction goes wild
(a thing moving more than 5 cm in a step) is not believed. ImaginedArm runs the grammar's own verbs in imagination
(mw_grammar.Executor), for longer imagined acts.

**Sure or not.** Every member of the ensemble imagines every experiment. If they agree on what the thing is (free,
constrained or fixed; liftable or not), MU trusts its imagination. If they disagree, the thing is unlike what MU has
known, and it must try for real (`sure` is False): a hidden joint cannot be seen, only felt (ADR-E64).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from step1.external.cw_objworld import step_objects, box_sdf
from step1.external.mu_probe import SceneGraph, MOVED, LEVEL
from step1.external.mw_grammar import Executor
from step1.external.mw_probe import PUSH, FIRST
from step1.external.mw_record import command

OPEN = 0.094                    # the pads' distance apart with the hand fully open (m): mw_objects' 2 x 0.047
TOUCH = 0.005                   # a pad within this of a thing's box touches it (m)


class ImaginedArm:
    """E imagined copies of a scene; copy e is imagined by member e % K. State: mov (E, N, 16), tips (E, 3, 3)."""

    def __init__(self, wm, hw, mov, tips, goals):
        self.wm, self.hw = wm, hw; self.K = wm.K
        self.mov = torch.as_tensor(np.asarray(mov), dtype=torch.float32)
        self.tips = torch.as_tensor(np.asarray(tips), dtype=torch.float32)
        self.goals = np.asarray(goals, float); self.E, self.N = self.mov.shape[:2]

    def ob(self):
        """MU's view of each copy (mw_objects.objects' layout)."""
        E = self.E; goal = np.zeros((E, 1, 10)); goal[:, 0, 3:6] = self.goals; goal[:, 0, 9] = 1.0
        goal[:, 0, 0:3] = self.mov[:, 0, 0:3].numpy() if self.N else 0.04
        tips = self.tips.numpy().astype(np.float64)
        grip = np.clip(np.linalg.norm(tips[:, 1] - tips[:, 0], axis=-1) / OPEN, 0, 1)
        return dict(movable=self.mov.numpy().astype(np.float64), fixed=np.zeros((E, 0, 10)), goal=goal, tips=tips,
                    grip=grip, goal_known=np.ones(E, bool), movable_names=[f"obj{k + 1}" for k in range(self.N)],
                    fixed_names=[], goal_names=["goal"])

    def senses(self):
        """Touch from geometry: each pad on each thing, as a force-like 1 when within TOUCH of its box."""
        S = dict(tips=self.tips.numpy().astype(np.float64), touch_obj=np.zeros((self.E, 3, max(self.N, 1)), np.float32))
        if self.N:
            sd, _ = box_sdf(self.tips[:, :2, None, :].expand(self.E, 2, self.N, 3),
                            self.mov[:, None, :, :10].expand(self.E, 2, self.N, 10))
            S["touch_obj"][:, :2, :self.N] = (sd.numpy() < TOUCH).astype(np.float32)
        S["touch_pos"] = np.zeros((self.E, 3, max(self.N, 1), 3))
        return S

    @torch.no_grad()
    def step(self, A):
        """One imagined step for actions A (E, 4). Copies are ordered goal-major (copy j * K + m: member m), so each
        member imagines its own copies in one batched pass (cw_objworld's forward_each)."""
        cmd = torch.as_tensor(np.stack([command(t, a) for t, a in zip(self.tips.numpy(), np.asarray(A))]),
                              dtype=torch.float32)
        K = self.K; G = self.E // K
        km = lambda x: x.reshape(G, K, *x.shape[1:]).transpose(0, 1)          # (K, G, ...)
        back = lambda x: x.transpose(0, 1).reshape(self.E, *x.shape[2:])
        fix = torch.zeros(K, G, 0, 10)
        dt = back(self.hw.forward_each(km(self.mov), fix, km(self.tips), km(cmd)))
        if self.N:
            self.mov = step_objects(self.mov, back(self.wm.forward_each(km(self.mov), fix, km(self.tips), km(cmd))))
        self.tips = self.tips + dt


POKE = 15                       # an imagined poke lasts this many steps, the hand moving 1 cm a step (CausalWorld's
                                # probes too are short and local: mu_probe)
WILD = 0.05                     # a member predicting a thing moves more than this in one step is not believed (m)


@torch.no_grad()
def _poke(wm, hw, mov, tips0, cmd, k):
    """Imagined pokes: copies e of the scene with the hand placed at tips0[e] (E, 3, 3) and commanded cmd[e] (9) each
    step for POKE steps, copy e imagined by member e % K. Returns object k's displacement (E, 3) and whether each copy's
    member stayed believable."""
    E = len(tips0); K = wm.K; G = E // K
    m = torch.as_tensor(np.repeat(np.asarray(mov)[None], E, 0), dtype=torch.float32)
    t = torch.as_tensor(np.asarray(tips0), dtype=torch.float32); c = torch.as_tensor(np.asarray(cmd), dtype=torch.float32)
    km = lambda x: x.reshape(G, K, *x.shape[1:]).transpose(0, 1)
    back = lambda x: x.transpose(0, 1).reshape(E, *x.shape[2:])
    fix = torch.zeros(K, G, 0, 10); p0 = m[:, k, 3:6].clone(); sane = torch.ones(E, dtype=torch.bool)
    for _ in range(POKE):
        dt = back(hw.forward_each(km(m), fix, km(t), km(c)))
        d = back(wm.forward_each(km(m), fix, km(t), km(c)))
        sane &= d[:, :, 0:3].norm(dim=-1).max(-1).values < WILD
        d = torch.where(sane[:, None, None], d, torch.zeros_like(d))
        m = step_objects(m, d); t = t + torch.where(sane[:, None, None], dt, torch.zeros_like(dt))
    return (m[:, k, 3:6] - p0).numpy(), sane.numpy()


def _push_place(x, d):
    """The closed hand just behind thing x (16) on the side away from d (3), at the thing's height: the pads together,
    the hand above them (the Sawyer's pads hang about 4.5 cm below its point)."""
    p, half = x[3:6], x[0:3] / 2
    c = p - d * (float(np.abs(d[:2]) @ half[:2]) + 0.015)
    c[2] = p[2] if d[2] == 0 else p[2] - d[2] * (half[2] + 0.015)
    return np.stack([c, c, c + np.array([0, 0, 0.045])])


def _pinch_place(x):
    """The pads on the thing's two sides across y, at its middle; the hand above."""
    p, half = x[3:6], x[0:3] / 2; off = np.array([0, half[1] + 0.003, 0])
    return np.stack([p - off, p + off, p + np.array([0, 0, 0.045])])


def probe_learned(wm, hw, mov, tips, dirs=8, detail=False):
    """mw_probe.probe_world's experiments imagined by the learned models, as short local pokes with the hand placed (see
    the module's docstring). mov (N, 16), tips (3, 3) as MU senses them now. Returns the scene graph (the members'
    majority), whether the members agreed on every thing (and stayed believable), and the imagined steps."""
    mov = np.asarray(mov, float); N = len(mov); K = wm.K
    g = SceneGraph(N); sure = True; used = 0; L = POKE * 0.01; doubt = {}; votes = {}
    D = [np.array([math.cos(2 * math.pi * j / dirs), math.sin(2 * math.pi * j / dirs), 0.0]) for j in range(dirs)]
    D.append(np.array([0.0, 0.0, -1.0]))
    for k in range(N):
        x = mov[k]
        tips0 = np.repeat(np.stack([_push_place(x, d) for d in D]), K, 0)                 # goal-major: (j, member)
        cmd = np.repeat(np.stack([np.tile(d * 0.01, 3) for d in D]), K, 0)
        disp, sane = _poke(wm, hw, mov, tips0, cmd, k); used += len(tips0) * POKE
        lift_cmd = np.array([0, 0.003, 0.01, 0, -0.003, 0.01, 0, 0, 0.01])            # squeeze and rise
        rise, sane_l = _poke(wm, hw, mov, np.repeat(_pinch_place(x)[None], K, 0), np.repeat(lift_cmd[None], K, 0), k)
        used += K * POKE
        disp = disp.reshape(len(D), K, 3); sane = sane.reshape(len(D), K)
        kinds = []
        for m in range(K):                                       # each member's reading, by mw_probe's rules
            moved = np.linalg.norm(disp[:, m], axis=-1) > MOVED * L
            if not moved.any():
                kind, ax = "fixed", None
            else:
                v = disp[moved, m] / np.linalg.norm(disp[moved, m], axis=-1, keepdims=True)
                w, U = np.linalg.eigh(v.T @ v / len(v)); share = float(w[-1] / max(w.sum(), 1e-12))
                kind, ax = ("constrained", U[:, -1] * np.sign(U[np.argmax(np.abs(U[:, -1])), -1])) if share > LEVEL \
                    else ("free", None)
            kinds.append((kind, ax, bool(rise[m, 2] > 0.4 * L)))
        names = [q[0] for q in kinds]; lifts = [q[2] for q in kinds]
        votes[k] = dict(kinds=kinds, sane=[bool(sane[:, m].all()) for m in range(K)],
                        sane_l=[bool(sane_l[m]) for m in range(K)])
        kind = max(set(names), key=names.count); liftable = sum(lifts) * 2 > K
        sure &= len(set(names)) == 1 and len(set(lifts)) == 1 and bool(sane.all()) and bool(sane_l.all())
        doubt[k] = dict(kind=len(set(names)) > 1 or not bool(sane.all()), lift=len(set(lifts)) > 1 or not bool(sane_l.all()))
        if kind == "constrained":
            axes = np.stack([q[1] for q in kinds if q[0] == "constrained"])
            g.rel[("constrained", k)] = 1.0; g.axis[k] = axes.mean(0) / max(np.linalg.norm(axes.mean(0)), 1e-9)
        else:
            g.rel[(kind, k)] = 1.0
        if liftable:
            g.rel[("liftable", k)] = 1.0
        elif kind != "fixed":
            g.rel[("unliftable", k)] = 1.0
    g.steps = used
    probe_learned.votes = votes                                   # (each member's reading, for free_unless_sure)
    return (g, sure, used, doubt) if detail else (g, sure, used)


STRONG = 4                      # members (of 5) that must agree before a thing is believed constrained or fixed


def free_unless_sure(votes, n):
    """The scene's structure when the models are unsure, without experiments (OBS 5.195): a thing is constrained (its
    axis, the agreeing members' mean) or fixed only if at least STRONG believable members say so, and liftable unless
    STRONG believable members say it is not. Otherwise free: the most general hypothesis, which acting corrects (a
    button believed free is still pressed home; a free thing believed constrained is only ever moved along a wrong
    axis)."""
    g = SceneGraph(n)
    for k in range(n):
        v = votes.get(k)
        ok = [m for m in range(len(v["kinds"])) if v["sane"][m]] if v else []
        kinds = [v["kinds"][m][0] for m in ok]
        if kinds.count("constrained") >= STRONG:
            axes = np.stack([v["kinds"][m][1] for m in ok if v["kinds"][m][0] == "constrained"])
            g.rel[("constrained", k)] = 1.0; g.axis[k] = axes.mean(0) / max(np.linalg.norm(axes.mean(0)), 1e-9)
        elif kinds.count("fixed") >= STRONG:
            g.rel[("fixed", k)] = 1.0
        else:
            g.rel[("free", k)] = 1.0
        okl = [m for m in range(len(v["kinds"])) if v["sane_l"][m]] if v else []
        if [v["kinds"][m][2] for m in okl].count(False) >= STRONG and not g.has("fixed", k):
            g.rel[("unliftable", k)] = 1.0
        elif not g.has("fixed", k):
            g.rel[("liftable", k)] = 1.0
    return g
