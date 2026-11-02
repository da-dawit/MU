"""Checks MU_TILT_EASE (OBS 5.277; cw_think.Thinker._feel), in seconds, without the simulator:
  python scripts/check_cw_tilt.py
a. off by default: a raised block carried 30 degrees off level keeps its squeeze, as before;
b. on: the squeeze eases 1 mm every EASE_EVERY steps while it is twisted, and stops at EASE_FLOOR;
c. on, a block carried level: the squeeze is unchanged.
"""
import importlib
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think(on):
    os.environ["MU_TILT_EASE"] = "1" if on else "0"
    from step1.external import cw_think
    return importlib.reload(cw_think)


def world(tilt_deg):
    """A cube raised 6 cm, rolled tilt_deg about x (its +-x faces stay upright), gripped on them; the goal far above."""
    a = math.radians(tilt_deg) / 2
    blk = np.zeros((1, 1, 16), np.float32); blk[0, 0, 0:3] = 0.065; blk[0, 0, 3:6] = (0.0, 0.0, 0.0925)
    blk[0, 0, 6:10] = (math.sin(a), 0.0, 0.0, math.cos(a))
    goal = np.zeros((1, 1, 16), np.float32); goal[0, 0, 0:3] = 0.065; goal[0, 0, 3:6] = (0.10, 0.0, 0.20); goal[0, 0, 9] = 1.0
    tips = np.array([[[0.0425, 0.0, 0.0925], [-0.0425, 0.0, 0.0925], [0.0, 0.1, 0.15]]], np.float32)
    return dict(movable=blk, fixed=np.zeros((1, 0, 16), np.float32), goal=goal, tips=tips)


def carried(TK, tilt_deg, steps, depth=0.02):
    """The squeeze after `steps` steps carrying a raised block tilt_deg off level."""
    mind = TK.Thinker(None, None, TK.Memory(), 1, imagine_on=False)
    ob = world(tilt_deg); mind.reset(ob)
    s = TK.subgoals(ob["movable"][0], ob["goal"][0], ob["fixed"][0])[0]
    p = dict(face=np.array([0, 2, -1]), lat=np.zeros(3), hfrac=np.full(3, 0.3), depth=depth, rate=0.005,
             use=np.array([True, True, False]), safe_z=-1.0)
    mind._adopt(0, mind._plan([p], [s]), 0, ob); mind.think = lambda ob_, worlds: None
    for _ in range(steps):
        mind.phase[0] = TK.CARRY; mind.rose[0] = True; mind.act(ob)
    return float(mind.plan.depth[0]), mind.events[0]


ok = True
TK = think(False)
d_off, ev_off = carried(TK, 30, 10)
a_ok = TK.TILT_EASE is False and abs(d_off - 0.02) < 1e-9 and "tilt" in ev_off
print(f"a. off by default: twisted 10 steps, the squeeze stays {d_off * 100:.1f} cm: {a_ok}"); ok &= a_ok
TK = think(True); on_flag = TK.TILT_EASE
d10, ev10 = carried(TK, 30, 10)
d_long, _ = carried(TK, 30, 400)
b_ok = on_flag is True and abs(d10 - 0.018) < 1e-9 and ev10.count("tilt-ease") == 2 and abs(d_long - TK.EASE_FLOOR) < 1e-9
print(f"b. on: 10 steps twisted -> {d10 * 100:.1f} cm (2 eases); 400 steps -> {d_long * 100:.1f} cm (the floor): {b_ok}"); ok &= b_ok
d_level, ev_level = carried(TK, 0, 10)
c_ok = abs(d_level - 0.02) < 1e-9 and "tilt-ease" not in ev_level
print(f"c. on, carried level: {d_level * 100:.1f} cm, unchanged: {c_ok}"); ok &= c_ok
think(False)
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
