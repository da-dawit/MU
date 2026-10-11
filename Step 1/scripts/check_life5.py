"""The life's per-step loop (cw_life5.live) against a fake simulator pool, seconds on a CPU (ADR-E53):
  PYTHONPATH=. python scripts/check_life5.py

Checks that a life runs and is recorded consistently: the body drains and can die (a dead slot is reborn), calls reach
the caregiver who feeds, soothes or guides (the guided hand overrides the robot's command in picking), mid-episode
shifts are sent, lives are recorded for the affect system (one sequence per life, decisions marked), the senses are
kept for the body-sense model, and the affect and body-sense models train on what was recorded.
"""
from __future__ import annotations

import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_mu2 as M                                         # noqa: E402
from step1.external import cw_mu4 as M4                                        # noqa: E402
from step1.external.cw_mu import TIP, CPOS, CSIZE, CQ, GPOS, GQ                # noqa: E402
import cw_life5 as L                                                           # noqa: E402

rng = np.random.default_rng(0); torch.manual_seed(0); dev = torch.device("cpu")
ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []


class FakePool:
    """Synthetic CausalWorld: fingertips go where commanded; the cube sits still; senses are random."""

    def __init__(self, n):
        self.n = n; self.scripted = 0; self.reset_calls = 0; self.shifts = 0

    def __len__(self):
        return self.n

    def protocol(self, bench, names, seeds):
        O = np.zeros((self.n, 56), np.float32)
        O[:, CSIZE] = 0.065; O[:, CPOS] = [0.0, 0.0, 0.0325]; O[:, CQ] = [0, 0, 0, 1]
        O[:, TIP] = np.tile([0.05, 0.0, 0.03, -0.03, 0.04, 0.03, -0.03, -0.04, 0.03], (self.n, 1))
        O[:, GPOS] = [0.05, 0.05, 0.08]; O[:, GQ] = [0, 0, 0, 1]
        self.O = O; return O.copy()

    def step(self, A, sense=False):
        O2 = self.O.copy(); O2[:, TIP] = A; self.O = O2
        I = [{"fractional_success": float(v)} for v in rng.uniform(0, 0.4, self.n)]
        S = {"torques": rng.normal(0, 0.15, (self.n, 9)).astype(np.float32),
             "tip_force": rng.uniform(0, 4, (self.n, 3)).astype(np.float32),
             "tip_force_cube": rng.uniform(0, 3, (self.n, 3)).astype(np.float32)}
        out = (O2.copy(), np.zeros(self.n), np.zeros(self.n, bool), I)
        return out + (S,) if sense else out

    def call_all(self, cmd, args):
        out = []
        for i, a in enumerate(args):
            if a == "reset":
                self.reset_calls += 1; out.append("ok")
            elif a == "act":
                self.scripted += 1; out.append(((self.O[i, TIP] + 0.001).tolist(), 2))
            else:
                out.append(None)
        return out

    def intervene_subset(self, idx, dicts):
        self.shifts += len(idx); return np.ones(len(idx), bool), self.O[list(idx)]


E, T = 6, 30
m = M.BodyWorld(dz=M.DZ, split=True, world_h=64, world_layers=2)
M4.THINK[:] = [(8, 1, 4), (16, 2, 8), (32, 2, 8)]
affect, bs, doubt, mem = M4.Affect(), M4.BodySense(h=32), M4.Doubt(64 + 8), M4.TouchMemory(dk=5)
bp = M4.BodyParams(delta0=0.03)                                                  # a hard body: some will die
body = M4.Body(E, bp); rec = M4.LifeRecorder(E)
care = M4.Caregiver(eps=1.0, rng=np.random.default_rng(1))                       # answers with any kind of care
mind = M4.Mind4(m, dev, E, affect=affect, bodysense=None, memory=mem, doubt=doubt, body_p=bp, synergy="grip", H=4,
                N=16, iters=1, elite=4, aim="grasp_low", approach_first=True, caution=0.0, feel_lr=0.01, feel_gain=0.0,
                k_plan=3)
mind.rng = np.random.default_rng(3)
pool = FakePool(E)
F, exp, sen, st = L.live(pool, "picking", mind, body, rec, care, rng, ["P10"] * E, list(range(E)), T, shift_p=1.0,
                         log=lambda *x: None)
res.append(ok(F.shape == (E, T) and exp[0].shape[:2] == (E, T) and sen[2].shape == (E * T, 3),
              f"life: an episode runs (fs {F.shape}, experience {exp[0].shape}, senses {sen[2].shape})"))
res.append(ok(st["deaths"] > 0 and (~body.alive).sum() == st["deaths"], f"life: bodies die ({st['deaths']} deaths)"))
res.append(ok(pool.shifts == E, f"life: every robot's world shifted once ({pool.shifts})"))
res.append(ok(st["calls"] > 0 and st["care"][1:].sum() > 0, f"life: calls ({st['calls']}) reach the caregiver, who "
              f"cares {st['care'].tolist()} (none, feed, soothe, guide)"))
res.append(ok(st["care"][3] == 0 or (pool.reset_calls > 0 and pool.scripted > 0),
              f"life: the guided hand runs CausalWorld's program ({pool.reset_calls} starts, {pool.scripted} steps)"))
segs = rec.segments()
dead_segs = [s for s in segs if s["dead"]]
res.append(ok(len(dead_segs) == st["deaths"] and all(s["D"][-1] == 1.0 for s in dead_segs),
              f"life: each death closes a life with drive 1 ({len(dead_segs)} closed)"))
res.append(ok(all(len(s["x"]) == len(s["a"]) == len(s["D"]) == len(s["dec"]) for s in segs) and
              sum(float(s["dec"].sum()) for s in segs) > 0, "life: records aligned, decision moments marked"))
nev = {b: int(sum(((sg["ev"] & b) > 0).sum() for sg in segs)) for b in (1, 2, 4)}
res.append(ok(nev[1] > 0 and nev[4] > 0, f"life: events recorded for the appraisal tests (shifts {nev[1]}, drops "
              f"{nev[2]}, care {nev[4]})"))
reborn = body.between_episodes()
res.append(ok(reborn.sum() == st["deaths"] and body.alive.all(), f"life: {int(reborn.sum())} dead slots reborn"))
loss = M4.train_affect(affect, segs, dev, steps=5, L=16, burn=4, batch=8, log=lambda *x: None)
r2 = M4.train_bodysense(bs, sen[0], sen[1], sen[2], sen[3], dev, steps=5, log=lambda *x: None)
res.append(ok(np.isfinite(loss) and torch.isfinite(r2).all(), f"life: affect (loss {loss:.3f}) and body sense train "
              f"on what was lived"))
print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)
