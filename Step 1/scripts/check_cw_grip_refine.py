"""Checks MU_GRIP_REFINE (OBS 5.228; cw_motor.GripMotor.babble), in seconds, without the simulator:
  python scripts/check_cw_grip_refine.py
a. off (the default): with only grips that failed, play draws a new grip exactly as before (the same random stream);
b. on: play refines the best grip felt so far among those that closed on the block (it slipped: -0.5), never one that
   did not close (-1); new grips still come with chance EXPLORE;
c. once a grip has felt good here, on and off choose the same way;
d. a saved motor gut carries neither cache.
"""
import importlib
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def motor(refine):
    os.environ["MU_GRIP_REFINE"] = "1" if refine else "0"
    from step1.external import cw_motor
    return importlib.reload(cw_motor)


def filled(CM, with_good=False):
    m = CM.GripMotor(); rng = np.random.default_rng(1); x = np.zeros(8); x[4:7] = 1.0
    slipped = m.sample(rng); dead = m.sample(rng)
    m.feel(x, dead, -1.0); m.feel(x, slipped, -0.5)
    if with_good:
        m.feel(x, m.sample(rng), 0.8)
    return m, x, slipped


def near(a, b):
    return a["pair"] == b["pair"] and a["axis"] == b["axis"] and abs(a["h"] - b["h"]) < 0.8


ok = True
CM = motor(False)
m, x, slipped = filled(CM)
r1, r2 = np.random.default_rng(7), np.random.default_rng(7)
a = [m.babble(x, r1) for _ in range(20)]; b = [CM.GripMotor.sample(r2) for _ in range(20)]
same = all(p["pair"] == q["pair"] and np.allclose(p["lat"], q["lat"]) and p["h"] == q["h"] for p, q in zip(a, b))
print(f"a. off: play draws new grips as before (the same random stream): {same}"); ok &= same

shares = []
for refine in (False, True):
    CM = motor(refine); m, x, slipped = filled(CM)
    rng = np.random.default_rng(7); out = [m.babble(x, rng) for _ in range(400)]
    shares.append(np.mean([near(g, slipped) for g in out]))
best = m.best_felt_near(x, n=3)
fine = len(best) == 1 and near(best[0], slipped) and shares[1] > shares[0] + 0.25
print(f"b. on: refines the grip that slipped ({shares[1]:.0%} of tries near it, against {shares[0]:.0%} off, by chance; "
      f"the one that never closed is not refined: {len(best) == 1}): {fine}"); ok &= fine

res = []
for refine in (False, True):
    CM = motor(refine); m, x, _ = filled(CM, with_good=True); rng = np.random.default_rng(3)
    res.append([m.babble(x, rng) for _ in range(30)])
same = all(p["pair"] == q["pair"] and np.allclose(p["lat"], q["lat"]) for p, q in zip(*res))
print(f"c. with a good grip, on and off choose alike: {same}"); ok &= same

m.best_near(x); m.best_felt_near(x)
st = pickle.loads(pickle.dumps(m)).__dict__
clean = "_good" not in st and "_closed" not in st
print(f"d. a saved motor gut carries no cache: {clean}"); ok &= clean
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
