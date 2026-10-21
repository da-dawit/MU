"""MU's record of its own experience on the Sawyer, in the form its world and hand models learn from (cw_objworld's
ObjectWorld and HandWorld, reused: ADR-E64). MU is Dawit Chun's idea.

  rec = Record(); pool.recorder = rec       # from now on every step MU takes in the pool is written down
  ...play, practice...
  data = rec.arrays()                       # mov, fix, tips, cmd, mov2, tips2: cw_objworld's training format

One transition per step:
- mov (N, 16): each object as MU sees it (mw_objects: size felt by the pads, position, orientation, velocity, spin);
- fix (0, 10): fixed things. The Sawyer's scenes give none; the solids MU feels by touch are a separate map
  (mw_felt), not inputs here;
- tips (3, 3): the right pad, the left pad and the hand (proprioception);
- cmd (9): what each was commanded to do this step. The hand moves by the action times mw_objects.ACTION_SCALE.
  Each pad moves with it and also toward the other (closing) or away (opening), by GRIP_STEP times the gripper's
  command, along the line between the pads;
- mov2, tips2: the same after the step.
Every step counts: play's, practice's, and those of the real experiments MU makes (mw_probe in place). The
record holds only what the robot senses and does; nothing comes from the simulator's insides.
"""
from __future__ import annotations

import numpy as np

from step1.external import mw_objects as MO

GRIP_STEP = 0.01                # how far a pad is commanded to move per step at full gripper command (m)


def command(tips, a):
    """Each tip's commanded displacement (9,) for the Sawyer's action a (4,): see the module's docstring."""
    tips = np.asarray(tips, float).reshape(3, 3); a = np.asarray(a, float)
    d = np.clip(a[:3], -1, 1) * MO.ACTION_SCALE
    between = tips[1] - tips[0]; n = np.linalg.norm(between)
    inward = between / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])            # from the right pad to the left
    g = float(np.clip(a[3], -1, 1)) * GRIP_STEP
    return np.concatenate([d + inward * g, d - inward * g, d])


class Record:
    def __init__(self, cap=2_000_000):
        self.rows = {k: [] for k in ("mov", "tips", "cmd", "mov2", "tips2")}; self.cap = cap
        self.felt = {}                                         # per pool: its FeltExtent (sizes felt by touch)

    def __len__(self):
        return len(self.rows["cmd"])

    def _felt(self, pool):
        if id(pool) not in self.felt:
            self.felt[id(pool)] = MO.FeltExtent(max(pool.layout.n_obj, 1))
        return self.felt[id(pool)]

    def add(self, pool, O, S, a, O2, S2):
        """One step: O, O2 (1, 39) Meta-World's state before and after; S, S2 the senses (with the world axis); a the
        action (4,)."""
        if len(self) >= self.cap:
            return
        felt = self._felt(pool); n = pool.layout.n_obj
        felt.feel(O2, S2)
        ob, ob2 = MO.objects(O, S, felt, n_obj=n), MO.objects(O2, S2, felt, n_obj=n)
        self.rows["mov"].append(ob["movable"][0]); self.rows["tips"].append(ob["tips"][0])
        self.rows["cmd"].append(command(ob["tips"][0], a))
        self.rows["mov2"].append(ob2["movable"][0]); self.rows["tips2"].append(ob2["tips"][0])

    def arrays(self):
        """The record as arrays, grouped by object count (tasks differ): {n_obj: dict(mov, fix, tips, cmd, mov2,
        tips2)}."""
        out = {}
        for j in range(len(self)):
            n = len(self.rows["mov"][j]); out.setdefault(n, {k: [] for k in self.rows})
            for k in self.rows:
                out[n][k].append(self.rows[k][j])
        res = {}
        for n, d in out.items():
            res[n] = {k: np.asarray(v, np.float32) for k, v in d.items()}
            res[n]["fix"] = np.zeros((len(res[n]["cmd"]), 0, 10), np.float32)
        return res
