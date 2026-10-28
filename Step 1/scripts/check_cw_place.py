"""Checks MU_PLACE (OBS 5.237; cw_think: placed where the goal is, not near it), in seconds, without the simulator:
  python scripts/check_cw_place.py
a. off: a block 1.0 cm from its goal's place is lowered, and at the bottom 1.5 cm off it is let go (the old 1.2 and
   2 cm), as before;
b. on: carried until within PLACE_TOL (4 mm), or 1.2 cm after PLACE_WAIT steps;
c. on, at the bottom: corrected while near (1.5 cm off it stays held), let go within PLACE_TOL or after PLACE_WAIT
   steps, taken up again 2 cm or more off (as before);
d. on: the felt progress at the bottom counts how near the place is.
"""
import importlib
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think(place):
    os.environ["MU_PLACE"] = "1" if place else "0"; os.environ["MU_TURN"] = "0"
    from step1.external import cw_think
    return importlib.reload(cw_think)


def scene(TK, phase, off_cm, n_in=5, z=0.08):
    size = (0.065, 0.065, 0.065)
    blk = np.zeros(16); blk[0:3] = size; blk[3:6] = (0.0, 0.0, z); blk[9] = 1.0
    goal = np.array([off_cm / 100.0, 0.0, 0.0325])
    h = size[0] / 2 + TK.TIP_R
    tips = np.array([[h, 0.0, z], [-h, 0.0, z], [0.0, 0.0, 0.20]])
    T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt)[None]
    plan = TK.Plan(face=T([0, 2, -1], torch.long), lat=T([0.0, 0.0, 0.0]), hfrac=T([0.0, 0.0, 0.0]), depth=T(0.01),
                   rate=T(0.005), goal=T(goal), carry_z=T(0.08), release=T(True, torch.bool), block=T(0, torch.long),
                   safe_z=T(0.12), use=T([True, True, False], torch.bool), yaw=T(0.0), sym=T(math.pi / 2))
    home = T([[0.1, 0.1, 0.2], [-0.1, 0.1, 0.2], [0.0, -0.1, 0.2]])
    _, nxt, _, metric = TK.controller(T(phase, torch.long), T(n_in, torch.long), plan, T(blk), T(tips), home, T(0.0325))
    return TK.PHASES[int(nxt[0])], float(metric[0])


ok = True
TK = think(False)
a1, _ = scene(TK, TK.CARRY, 1.0)
a2, _ = scene(TK, TK.LOWER, 1.5, z=0.0335)
a_ok = a1 == "lower" and a2 == "release"
print(f"a. off: carried 1.0 cm off -> {a1}; at the bottom 1.5 cm off -> {a2}: {a_ok}"); ok &= a_ok

TK = think(True)
b1, _ = scene(TK, TK.CARRY, 1.0)
b2, _ = scene(TK, TK.CARRY, 0.3)
b3, _ = scene(TK, TK.CARRY, 1.0, n_in=TK.PLACE_WAIT)
b_ok = b1 == "carry" and b2 == "lower" and b3 == "lower"
print(f"b. on: carried 1.0 cm off -> {b1}, 0.3 cm -> {b2}, 1.0 cm after PLACE_WAIT -> {b3}: {b_ok}"); ok &= b_ok

c1, _ = scene(TK, TK.LOWER, 1.5, z=0.0335)
c2, _ = scene(TK, TK.LOWER, 0.3, z=0.0335)
c3, _ = scene(TK, TK.LOWER, 1.5, n_in=TK.PLACE_WAIT, z=0.0335)
c4, _ = scene(TK, TK.LOWER, 2.5, z=0.0335)
c_ok = c1 == "lower" and c2 == "release" and c3 == "release" and c4 == "approach"
print(f"c. on, at the bottom: 1.5 cm off -> {c1}, 0.3 cm -> {c2}, 1.5 cm after PLACE_WAIT -> {c3}, 2.5 cm -> {c4}: {c_ok}")
ok &= c_ok

_, m_far = scene(TK, TK.LOWER, 1.5, z=0.0335)
_, m_near = scene(TK, TK.LOWER, 0.5, z=0.0335)
d_ok = m_near > m_far + 0.009
print(f"d. on: at the bottom, 0.5 cm off feels {m_near - m_far:+.4f} better than 1.5 cm: {d_ok}"); ok &= d_ok
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
