"""Checks MU_LIFT_STRAIGHT (OBS 5.273; cw_think.straight_lift and Thinker.act), in seconds, without the simulator:
  python scripts/check_cw_lift.py
a. off by default;
b. the rule: no drift, no move; a drift of 3 mm, brought back exactly; of 2 cm, back by at most STEP / 4, the right way;
c. in act: a block lifted at the origin and drifted 3 mm across: on, only the gripping fingers' targets come back 3 mm
   (the free finger's do not); not lifting, or off, the targets are those of the code without it;
d. MU_LIFT_GUIDE (OBS 5.276): a lift toward a goal held in the air 5 cm across goes toward it by STEP / 4, gripping
   fingers only; toward a goal to be set down, or off, the targets are those of the code without it.
"""
import importlib
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think(on, guide=False):
    os.environ["MU_LIFT_STRAIGHT"] = "1" if on else "0"
    os.environ["MU_LIFT_GUIDE"] = "1" if guide else "0"
    from step1.external import cw_think
    return importlib.reload(cw_think)


def world(x, goal_at=(0.0, 0.0, 0.15)):
    """One world: a picking cube at (x, 0) resting, its goal (by default 15 cm straight above the origin), the tips."""
    blk = np.zeros((1, 1, 16), np.float32); blk[0, 0, 0:3] = 0.065; blk[0, 0, 3:6] = (x, 0.0, 0.0325); blk[0, 0, 9] = 1.0
    goal = np.zeros((1, 1, 16), np.float32); goal[0, 0, 0:3] = 0.065; goal[0, 0, 3:6] = goal_at; goal[0, 0, 9] = 1.0
    tips = np.array([[[0.05 + x, 0.0, 0.04], [-0.05 + x, 0.0, 0.04], [0.0, 0.1, 0.10]]], np.float32)
    return dict(movable=blk, fixed=np.zeros((1, 0, 16), np.float32), goal=goal, tips=tips)


def lifted_targets(TK, x_now, phase, goal_at=(0.0, 0.0, 0.15)):
    """The targets of a mind whose lift began with the block at the origin, the block now at x_now."""
    mind = TK.Thinker(None, None, TK.Memory(), 1, imagine_on=False)
    ob0 = world(0.0, goal_at); mind.reset(ob0)
    s = TK.subgoals(ob0["movable"][0], ob0["goal"][0], ob0["fixed"][0])[0]
    p = dict(face=np.array([0, 2, -1]), lat=np.zeros(3), hfrac=np.full(3, 0.3), depth=0.01, rate=0.005,
             use=np.array([True, True, False]), safe_z=-1.0)
    mind._adopt(0, mind._plan([p], [s]), 0, ob0); mind.think = lambda ob, worlds: None
    mind.phase[0] = phase; mind.act(ob0)                                   # the lift begins at the origin
    mind.phase[0] = phase
    return mind.act(world(x_now, goal_at)).reshape(3, 3)


ok = True
TK = think(False)
a_ok = TK.LIFT_STRAIGHT is False
print(f"a. off by default: {a_ok}"); ok &= a_ok
S, cap = TK.straight_lift, TK.STEP / 4
b_ok = (np.allclose(S((0.0, 0.0), (0.0, 0.0)), 0) and np.allclose(S((0.0, 0.0), (0.003, 0.0)), (-0.003, 0.0))
        and abs(np.linalg.norm(S((0.0, 0.0), (0.02, 0.0))) - cap) < 1e-12 and S((0.0, 0.0), (0.02, 0.0))[0] < 0)
print(f"b. back by the drift, at most {cap * 1000:.0f} mm a step, the right way: {b_ok}"); ok &= b_ok
off_l = lifted_targets(TK, 0.003, TK.LIFT); off_c = lifted_targets(TK, 0.003, TK.CARRY)
TK = think(True)
on_l = lifted_targets(TK, 0.003, TK.LIFT); on_c = lifted_targets(TK, 0.003, TK.CARRY)
d = on_l - off_l
c_ok = (np.allclose(d[0:2, 0], -0.003, atol=1e-6) and np.allclose(d[0:2, 1:3], 0, atol=1e-6) and np.allclose(d[2], 0, atol=1e-6)
        and np.allclose(on_c, off_c, atol=1e-6))
print(f"c. lifting, the gripping fingers come back {d[0, 0] * 1000:+.1f} and {d[1, 0] * 1000:+.1f} mm, the free one "
      f"{d[2, 0] * 1000:+.1f}; carrying, unchanged: {c_ok}"); ok &= c_ok
TK = think(False)
aside, down = (0.05, 0.0, 0.15), (0.05, 0.0, 0.0325)
off_a = lifted_targets(TK, 0.003, TK.LIFT, aside); off_d = lifted_targets(TK, 0.003, TK.LIFT, down)
TK = think(False, guide=True); g_on = TK.LIFT_GUIDE
on_a = lifted_targets(TK, 0.003, TK.LIFT, aside); on_d = lifted_targets(TK, 0.003, TK.LIFT, down)
e = on_a - off_a
d_ok = (g_on is True and np.allclose(e[0:2, 0], cap, atol=1e-6) and np.allclose(e[0:2, 1:3], 0, atol=1e-6)
        and np.allclose(e[2], 0, atol=1e-6) and np.allclose(on_d, off_d, atol=1e-6))
print(f"d. MU_LIFT_GUIDE: toward a goal in the air the gripping fingers go {e[0, 0] * 1000:+.1f} mm across (the free "
      f"{e[2, 0] * 1000:+.1f}); toward a goal to be set down, unchanged: {d_ok}"); ok &= d_ok
think(False)
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
