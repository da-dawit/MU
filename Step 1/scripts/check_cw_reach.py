"""Checks MU_REACH_SOLID (OBS 5.289; cw_think.map_grip, subgoals, Thinker.think; cw_motor.Reach), in seconds, without the
simulator:
  python scripts/check_cw_reach.py
a. off by default: past a wall the mind finds no grip, and a retry from beyond the block goes straight through it;
b. on: past a wall it finds a grip, and a spot a wall stands on is still refused;
c. on: a retry from beyond the block reaches over it, and over the wall when one stands in the scene;
d. on: a first approach from home with a clear way is unchanged (direct, the same faces);
e. on: the learned-grip mind's Reach says the same.
"""
import importlib
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think_mod(on):
    os.environ["MU_REACH_SOLID"] = "1" if on else "0"
    from step1.external import cw_think
    return importlib.reload(cw_think)


HOME = np.array([[-0.06, 0.16, 0.05], [0.17, -0.03, 0.05], [-0.11, -0.13, 0.05]], np.float32)
WALL = np.zeros((1, 10), np.float32); WALL[0, 0:3] = (0.5, 0.015, 0.065); WALL[0, 3:6] = (0.0, 0.0, 0.0325); WALL[0, 9] = 1.0


def block(x, y):
    b = np.zeros(16, np.float32); b[0:3] = 0.065; b[3:6] = (x, y, 0.0325); b[9] = 1.0
    return b


def episode(TK):
    return TK.Episode(face=np.array([0, 2, -1]), lat=np.zeros(3), hfrac=np.full(3, 0.3), touching=np.array([True, True, False]),
                      depth=0.01, rate=0.005, size=np.full(3, 0.065), rise=0.1, held=60)


def plan_at(TK, b, tips, fix=None):
    fix = np.zeros((0, 16), np.float32) if fix is None else np.pad(fix, ((0, 0), (0, 6)))
    goal = block(0.0, 0.09)[None, None]
    ob0 = dict(movable=b[None, None].copy(), fixed=fix[None], goal=goal, tips=HOME[None])
    mem = TK.Memory(); mem.write(episode(TK))
    m = TK.Thinker(None, None, mem, 1, imagine_on=False, rng=np.random.default_rng(0)); m.reset(ob0)
    m.think(dict(ob0, tips=np.asarray(tips, np.float32)[None]), [0])
    return float(m.plan.safe_z[0]), m.plan.face[0].tolist()


ok = True
beyond = block(0.0, 0.09)
# fingers 1 and 2 grip +x and -x: finger 1 stands on the far side (-x), so its straight way crosses the block
retry = np.array([[-0.06, 0.16, 0.05], [-0.07, -0.09, 0.03], [0.07, -0.09, 0.03]], np.float32)
TK = think_mod(False)
_, c_off = TK.map_grip(episode(TK), beyond, HOME, WALL, walls=WALL)
sz_off, _ = plan_at(TK, block(0.0, -0.09), retry)
a_ok = TK.REACH_SOLID is False and not np.isfinite(c_off) and sz_off == -1.0
print(f"a. off: past the wall no grip ({c_off}); a retry goes straight (safe_z {sz_off}): {a_ok}"); ok &= a_ok
sz_first_off, f_first_off = plan_at(TK, block(0.0, -0.09), HOME)
TK = think_mod(True)
f_on, c_on = TK.map_grip(episode(TK), beyond, HOME, WALL, walls=WALL)
inside = TK._clear_spot([0.0, 0.0, 0.03], WALL); free = TK._clear_spot([0.0, 0.09, 0.03], WALL)
b_ok = np.isfinite(c_on) and not inside and free
print(f"b. on: past the wall a grip, faces {f_on.tolist()}; a spot in the wall refused, a free one not: {b_ok}"); ok &= b_ok
sz_on, _ = plan_at(TK, block(0.0, -0.09), retry)
sz_wall, _ = plan_at(TK, block(0.0, -0.09), retry, WALL)
c_ok = sz_on >= 0.08 - 1e-6 and sz_wall >= 0.065 + 0.025 - 1e-6
print(f"c. on: a retry reaches over the block (safe_z {sz_on:.3f}), over the wall too ({sz_wall:.3f}): {c_ok}"); ok &= c_ok
sz_first_on, f_first_on = plan_at(TK, block(0.0, -0.09), HOME)
d_ok = sz_first_on == -1.0 and sz_first_off == -1.0 and f_first_on == f_first_off
print(f"d. on: a first approach is unchanged (safe_z {sz_first_on}, faces {f_first_on}): {d_ok}"); ok &= d_ok
from step1.external import cw_motor as CM                                       # noqa: E402
importlib.reload(CM)
R_on = CM.Reach(block(0.0, -0.09), HOME, np.zeros((0, 10), np.float32), retry)
R_far = CM.Reach(beyond, HOME, WALL, HOME)
e_ok = (not R_on.now_ok[1, 0]) and R_on.now_ok[2, 0] and R_far.home_ok.sum(1).min() >= 1
print(f"e. on: Reach sees the block on the way (finger 1 to face 0: {R_on.now_ok[1, 0]}) and past the wall (home_ok {R_far.home_ok.sum(1).tolist()}): {e_ok}"); ok &= bool(e_ok)
think_mod(False)
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
