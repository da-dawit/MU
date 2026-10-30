"""Checks MU_GRASP_SEEN (OBS 5.248; mw_motor.grasp_top, mw_see.SeenMap.top), in seconds, without the simulator:
  python scripts/check_mw_grasp_seen.py
a. off (the default): no thing's range changes (grasp_top None), and new and changed ways are drawn exactly as before
   (the same random stream as without a range); the parts as before;
b. on: a thing seen 9 cm tall above its point may be held up to +9 cm (new grasps drawn up to it, none outside); one
   seen 1 cm above, as before (+4 cm); one seen 30 cm above, at most a hand's length (+10 cm); a view without tops (a
   saved mind's) or no view: as before;
c. on, the parts: the height part keeps bins 1 cm wide (+2 and +3 cm apart, as before) over the whole reach (+8 cm its
   own bin), and no two parts share a bin.
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def motor(on, parts=1):
    os.environ["MU_GRASP_SEEN"] = "1" if on else "0"; os.environ["MU_GRASP_HIGH"] = "0"
    os.environ["MU_MOTOR_PARTS"] = str(parts)
    from step1.external import mw_motor
    return importlib.reload(mw_motor)


class Seen:                                     # a view: thing k at its point, with its top seen closely (or none)
    def __init__(self, z, top):
        self.z, self.t = z, top

    def thing(self, k):
        return np.array([0.0, 0.6, self.z]), 0.0, np.zeros((1, 2))

    def top(self, k):
        return self.t


class OldSeen(Seen):                            # a view saved before the close look
    top = property(lambda self: (lambda k: None))


def draws(M, hi=None, n=400, seed=0):
    rng = np.random.default_rng(seed); out = []
    for i in range(n):
        th = M.Motor.sample("carry_over", rng, hi=hi) if hi is not None else M.Motor.sample("carry_over", rng)
        out.append(th); out.append(M.Motor.perturb("carry_over", th, rng, hi=hi) if hi is not None
                                   else M.Motor.perturb("carry_over", th, rng))
    return out


ok = True
off = motor(False)
A = draws(off); B = draws(off, hi=None)
same = all(np.allclose(a["off"], b["off"]) and a["clear"] == b["clear"] for a, b in zip(A, B))
th = dict(off=np.array([0.0, 0.0, 0.02]), clear=0.06, lift=0.1)
a_ok = (off.grasp_top(Seen(0.016, 0.106), 0) is None and same and off.Motor.parts("carry_over", th)[2] == 2 * off.MP_BINS + 4)
print(f"a. off by default: no range changes, draws and parts as before: {a_ok}"); ok &= a_ok
on = motor(True)
g_lid, g_puck, g_tall = on.grasp_top(Seen(0.016, 0.106), 0), on.grasp_top(Seen(0.02, 0.03), 0), on.grasp_top(Seen(0.0, 0.3), 0)
z = np.array([t["off"][2] for t in draws(on, hi=g_lid, n=2000)])
zp = np.array([t["off"][2] for t in draws(on, hi=g_puck, n=2000)])
b_ok = (abs(g_lid - 0.09) < 1e-9 and abs(g_puck - 0.04) < 1e-9 and abs(g_tall - 0.10) < 1e-9 and z.max() <= g_lid + 1e-12
        and (z > 0.06).mean() > 0.2 and zp.max() <= 0.04 + 1e-12 and on.grasp_top(OldSeen(0.02, None), 0) is None
        and on.grasp_top(None, 0) is None)
print(f"b. on: the lid's top lets a hand close up to +{g_lid:.2f} m ({np.mean(z > 0.06):.0%} of new grasps above +6 cm), the "
      f"puck's as before (+{g_puck:.2f}), the tallest at most +{g_tall:.2f}; old or no views as before: {b_ok}"); ok &= b_ok
P = lambda zz: on.Motor.parts("carry_over", dict(off=np.array([0.0, 0.0, zz]), clear=0.06, lift=0.1))
p2, p3, p8 = P(0.02), P(0.03), P(0.08)
rng = np.random.default_rng(1); spans = {}
for _ in range(3000):
    t = on.Motor.sample("carry_over", rng, hi=0.10)
    for j, v in enumerate(on.Motor.parts("carry_over", t)):
        spans.setdefault(j, set()).add(v)
disjoint = all(not (spans[i] & spans[j]) for i in spans for j in spans if i < j)
c_ok = p2[2] != p3[2] and p8[2] not in (p2[2], p3[2]) and p2[2] - 2 * on.MP_BINS == 4 and disjoint
print(f"c. on, the parts: height bins 1 cm wide ({p2[2]}, {p3[2]}, {p8[2]}), no two parts share a bin: {c_ok}"); ok &= c_ok
motor(False)
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
