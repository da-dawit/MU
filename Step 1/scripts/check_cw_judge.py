"""Checks the felt judge (ADR-E87; cw_judge, Thinker.think with a judge), in seconds, without the simulator:
  python scripts/check_cw_judge.py
a. without a judge, think() chooses as before (here: the better-felt episode, a light squeeze);
b. with a judge whose tries say firm grips worked here and light ones failed, think() adopts a firm grip;
c. the judge stays out of a task it never practised.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import cw_think as TK                                       # noqa: E402
from step1.external import cw_judge as CJ                                       # noqa: E402


def world():
    blk = np.zeros((1, 1, 16), np.float32); blk[0, 0, 0:3] = 0.065; blk[0, 0, 3:6] = (0.0, 0.0, 0.0325); blk[0, 0, 9] = 1.0
    goal = np.zeros((1, 1, 16), np.float32); goal[0, 0, 0:3] = 0.065; goal[0, 0, 3:6] = (0.0, 0.05, 0.15); goal[0, 0, 9] = 1.0
    tips = np.array([[[0.1, 0.0, 0.1], [-0.1, 0.0, 0.1], [0.0, 0.1, 0.10]]], np.float32)
    return dict(movable=blk, fixed=np.zeros((1, 0, 16), np.float32), goal=goal, tips=tips)


def mind_with(judge, task="picking"):
    mem = TK.Memory()
    for depth, rise in ((0.005, 0.10), (0.02, 0.05)):            # a light grip felt better than a firm one
        mem.write(TK.Episode(face=np.array([0, 2, -1]), lat=np.zeros(3), hfrac=np.full(3, 0.3),
                             touching=np.array([True, True, False]), depth=depth, rate=0.005, size=np.full(3, 0.065),
                             rise=rise, held=60))
    m = TK.Thinker(None, None, mem, 1, imagine_on=False, rng=np.random.default_rng(0)); m.task = task; m.judge = judge
    ob = world(); m.reset(ob); m.think(ob, [0])
    return float(m.plan.depth[0]), m, ob


ok = True
d0, m0, ob = mind_with(None)
a_ok = d0 < 0.01
print(f"a. no judge: the better-felt light grip ({d0 * 100:.2f} cm): {a_ok}"); ok &= a_ok
# the judge's tries: in this world, grips like the firm one carried the task, grips like the light one did not
s = TK.subgoals(ob["movable"][0], ob["goal"][0], ob["fixed"][0])[0]
X, y = [], []
for depth, fs in ((0.02, 1.0), (0.005, 0.0)):
    for r in range(30):
        cand = dict(face=np.array([0, 2, -1]), lat=np.zeros(3), hfrac=np.full(3, 0.3), use=np.array([True, True, False]),
                    depth=depth * (1 + 0.02 * r), rate=0.005, valence=0.5, source="")
        X.append(CJ.features(ob["movable"][0], m0.home_np[0], cand, s)); y.append(fs)
J = CJ.Judge({"picking": (np.array(X), np.array(y))})
d1, _, _ = mind_with(J)
b_ok = d1 > 0.015
print(f"b. a judge from tries: the firm grip ({d1 * 100:.2f} cm): {b_ok}"); ok &= b_ok
d2, _, _ = mind_with(J, task="pushing")
c_ok = abs(d2 - d0) < 1e-9
print(f"c. a task it never practised: as without it ({d2 * 100:.2f} cm): {c_ok}"); ok &= c_ok
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
