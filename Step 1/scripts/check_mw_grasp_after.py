"""Checks MU_GRASP_SEEN_AFTER (OBS 5.251; mw_motor.widen_now, mw_mind's way_to), in seconds, without the simulator:
  python scripts/check_mw_grasp_after.py
a. off (the default): with MU_GRASP_SEEN on, a hand may look as high as a thing's top at once (OBS 5.248); with it off
   nothing changes;
b. the rule: a hand looks higher on a thing only once 3 or more grasps of it were tried in the task and fewer than half
   held; once it has, it stays so;
c. in way_to: a lid whose low grasps keep failing is grasped up to its top after its third failure; a hammer held low
   most of the time never is; another scene's tally does not count.
"""
import importlib
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def mods(seen, after):
    os.environ["MU_GRASP_SEEN"] = "1" if seen else "0"; os.environ["MU_GRASP_SEEN_AFTER"] = str(after)
    os.environ["MU_GRASP_HIGH"] = "0"; os.environ["MU_MOTOR_PARTS"] = "1"
    from step1.external import mw_motor, mw_mind
    importlib.reload(mw_motor)
    return mw_motor, importlib.reload(mw_mind)


class Seen:                                     # thing 0 seen 9 cm tall above its point (a lid by its handle)
    def thing(self, k):
        return np.array([0.0, 0.6, 0.016]), 0.0, np.zeros((1, 2))

    def top(self, k):
        return 0.106


class Motor:                                    # records the reach each choice was given
    def __init__(self):
        self.his = []

    def choose(self, x, verb, rng, remembered=(), lesion=False, hi=None, new=8):
        self.his.append(hi); return dict(off=np.zeros(3), clear=0.06)


def stub(M, scene):
    me = types.SimpleNamespace(motor=Motor(), rng=np.random.default_rng(0), now=dict(seen=Seen(), body=np.zeros(3), scene=scene),
                               grasp_tally={})
    me.motor_x = lambda g, k, w, verb, fresh=True: np.zeros(3)
    return me


def choose(M, me):
    M.MWMind.way_to(me, None, 0, None, "carry")
    return me.motor.his[-1]


ok = True
MT, MM = mods(True, 0)
me = stub(MM, "s1"); a1 = choose(MM, me)
MT2, MM2 = mods(False, 0)
me2 = stub(MM2, "s1"); a2 = choose(MM2, me2)
a_ok = MT.SEEN_AFTER == 0 and abs(a1 - 0.09) < 1e-9 and a2 is None
print(f"a. off: with MU_GRASP_SEEN at once (+{a1:.2f} m), without it nothing (hi {a2}): {a_ok}"); ok &= a_ok
MT, MM = mods(True, 3)
W = MT.widen_now
b_ok = (not W([0, 0, False]) and not W([2, 0, False]) and W([3, 1, False]) and not W([3, 2, False]) and not W([4, 2, False])
        and W([5, 2, False]) and not W([3, 3, False]) and W([1, 0, True]) and W([0, 0, False], after=0))
print(f"b. the rule: looks higher after 3 grasps of which fewer than half held, and stays so: {b_ok}"); ok &= b_ok
lid = stub(MM, "lid scene"); his = []
for held in (0, 0, 0, 1):                      # three low grasps fail, then (higher) one holds
    his.append(choose(MM, lid)); t = lid.grasp_tally.setdefault(("lid scene", 0), [0, 0, False]); t[0] += 1; t[1] += held
his.append(choose(MM, lid))
ham = stub(MM, "hammer scene"); hh = []
for held in (1, 1, 0, 1, 1, 0, 1):              # held low most of the time
    hh.append(choose(MM, ham)); t = ham.grasp_tally.setdefault(("hammer scene", 0), [0, 0, False]); t[0] += 1; t[1] += held
other = stub(MM, "another scene"); other.grasp_tally = {("lid scene", 0): [5, 0, True]}
c_ok = (his[:3] == [None, None, None] and abs(his[3] - 0.09) < 1e-9 and abs(his[4] - 0.09) < 1e-9
        and all(h is None for h in hh) and choose(MM, other) is None)
print(f"c. in way_to: the lid looks higher after its third failure ({his}), the hammer never, another scene not: {c_ok}")
ok &= c_ok
mods(False, 0)
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
