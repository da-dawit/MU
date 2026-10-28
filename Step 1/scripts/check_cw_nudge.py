"""Checks MU_NUDGE (OBS 5.238; cw_think: the push grows while a held block will not slide), in seconds, without the
simulator:
  python scripts/check_cw_nudge.py
a. off, or on before any stalled step: the carried block's targets are those without it;
b. on (0.25), 4 stalled steps, 3 mm from the goal: the push is twice the gap (the gripping fingers' targets 6 mm on);
c. on, far from the goal: never more than the controller's step (c_xy);
d. imagination (no stall given): as without it.
"""
import importlib
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think(nudge):
    os.environ["MU_NUDGE"] = str(nudge); os.environ["MU_PLACE"] = "1"; os.environ["MU_TURN"] = "0"
    from step1.external import cw_think
    return importlib.reload(cw_think)


def targets(TK, off_cm, stall):
    size = (0.065, 0.065, 0.065)
    blk = np.zeros(16); blk[0:3] = size; blk[3:6] = (0.0, 0.0, 0.0335); blk[9] = 1.0
    goal = np.array([off_cm / 100.0, 0.0, 0.0325])
    h = size[0] / 2 + TK.TIP_R
    tips = np.array([[h, 0.0, 0.0335], [-h, 0.0, 0.0335], [0.0, 0.0, 0.20]])
    T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt)[None]
    plan = TK.Plan(face=T([0, 2, -1], torch.long), lat=T([0.0, 0.0, 0.0]), hfrac=T([0.0, 0.0, 0.0]), depth=T(0.0),
                   rate=T(0.005), goal=T(goal), carry_z=T(0.0335), release=T(True, torch.bool), block=T(0, torch.long),
                   safe_z=T(0.12), use=T([True, True, False], torch.bool), yaw=T(0.0), sym=T(math.pi / 2))
    home = T([[0.1, 0.1, 0.2], [-0.1, 0.1, 0.2], [0.0, -0.1, 0.2]])
    st = None if stall is None else T(stall, torch.long)
    tgt, _, _, _ = TK.controller(T(TK.CARRY, torch.long), T(5, torch.long), plan, T(blk), T(tips), home, T(0.0325),
                                 stall=st)
    return tgt.view(3, 3).numpy(), tips


ok = True
TK = think(0)
t_off, tips = targets(TK, 0.3, 4)
TK = think(0.25)
t0, _ = targets(TK, 0.3, 0)
a_ok = np.allclose(t_off, t0)
print(f"a. off, and on before any stalled step: the same targets: {a_ok}"); ok &= a_ok
t4, _ = targets(TK, 0.3, 4)
moved_off, moved_on = t_off[0, 0] - tips[0, 0], t4[0, 0] - tips[0, 0]
b_ok = abs(moved_on - 2 * moved_off) < 1e-6 and np.allclose(t4[2], t_off[2])
print(f"b. on, 4 stalled steps, 3 mm off: the push {1000 * moved_on:.1f} mm against {1000 * moved_off:.1f} mm "
      f"(twice), the free finger still: {b_ok}"); ok &= b_ok
tf, _ = targets(TK, 5.0, 8)
c_xy = TK.STEP / 2
c_ok = (tf[0, 0] - tips[0, 0]) <= c_xy + 1e-6
print(f"c. far, 8 stalled steps: the push {1000 * (tf[0, 0] - tips[0, 0]):.1f} mm, at most c_xy {1000 * c_xy:.1f} mm: "
      f"{c_ok}"); ok &= c_ok
ti, _ = targets(TK, 0.3, None)
d_ok = np.allclose(ti, t_off)
print(f"d. imagination (no stall given): as without it: {d_ok}"); ok &= d_ok
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
