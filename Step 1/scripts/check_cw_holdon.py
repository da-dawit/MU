"""Checks MU_HOLD_ON (OBS 5.274; cw_think.Thinker._feel), in seconds, without the simulator:
  python scripts/check_cw_holdon.py
a. off by default: frustration at its peak with a raised block carried makes MU think again (DONE), as before;
b. on: the same raised block is held on (still carried, "persist"), and the temperature of thought still rises;
c. on, a block that never rose: MU thinks again, as before.
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think(on):
    os.environ["MU_HOLD_ON"] = "1" if on else "0"
    from step1.external import cw_think
    return importlib.reload(cw_think)


def world():
    blk = np.zeros((1, 1, 16), np.float32); blk[0, 0, 0:3] = 0.065; blk[0, 0, 3:6] = (0.0, 0.0, 0.0325); blk[0, 0, 9] = 1.0
    goal = np.zeros((1, 1, 16), np.float32); goal[0, 0, 0:3] = 0.065; goal[0, 0, 3:6] = (0.10, 0.0, 0.15); goal[0, 0, 9] = 1.0
    tips = np.array([[[0.05, 0.0, 0.04], [-0.05, 0.0, 0.04], [0.0, 0.1, 0.10]]], np.float32)
    return dict(movable=blk, fixed=np.zeros((1, 0, 16), np.float32), goal=goal, tips=tips)


def peak(TK, rose):
    """A carry that has made no progress for patience - 1 steps: one step more. Returns (phase, last event, temperature)."""
    mind = TK.Thinker(None, None, TK.Memory(), 1, imagine_on=False)
    ob = world(); mind.reset(ob)
    s = TK.subgoals(ob["movable"][0], ob["goal"][0], ob["fixed"][0])[0]
    p = dict(face=np.array([0, 2, -1]), lat=np.zeros(3), hfrac=np.full(3, 0.3), depth=0.01, rate=0.005,
             use=np.array([True, True, False]), safe_z=-1.0)
    mind._adopt(0, mind._plan([p], [s]), 0, ob); mind.think = lambda ob_, worlds: None
    mind.phase[0] = TK.CARRY; mind.rose[0] = rose; mind.stall[0] = mind.patience - 1; mind.best_dist[0] = np.inf
    mind.act(ob)
    return int(mind.phase[0]), (mind.events[0][-1] if mind.events[0] else ""), float(mind.temperature[0])


ok = True
TK = think(False)
ph, ev, temp = peak(TK, True)
a_ok = TK.HOLD_ON is False and ph == TK.DONE and temp > 0
print(f"a. off by default: a raised block's carry at frustration's peak thinks again ({TK.PHASES[ph]}): {a_ok}"); ok &= a_ok
TK = think(True); on_flag = TK.HOLD_ON
ph, ev, temp = peak(TK, True)
b_ok = on_flag is True and ph == TK.CARRY and ev == "persist" and temp > 0
print(f"b. on: held on ({TK.PHASES[ph]}, {ev}), the temperature still rising ({temp:.2f}): {b_ok}"); ok &= b_ok
ph, ev, temp = peak(TK, False)
c_ok = ph == TK.DONE
print(f"c. on, a block that never rose: thinks again ({TK.PHASES[ph]}): {c_ok}"); ok &= c_ok
think(False)
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
