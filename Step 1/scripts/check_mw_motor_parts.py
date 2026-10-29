"""Checks MU_MOTOR_PARTS (OBS 5.241; mw_motor.Motor.parts_value, propose), in seconds, without the simulator:
  python scripts/check_mw_motor_parts.py
a. off (the default): play and a task's new ways are drawn as before (the same random stream);
b. on: a verb's rows grow try by try and equal ones made at once, also after old tries are let go;
c. on: where only grasps closing near the thing's point kept it, the grasps proposed close near it far more often;
d. on: tries on two things unlike each other teach each its own (one kept held high, the other low);
e. a saved motor gut carries no cache, and its values come back the same;
f. on: 200 proposals (64 draws each) after 20,000 tries take seconds, not minutes.
"""
import importlib
import math
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def motor(parts):
    os.environ["MU_MOTOR_PARTS"] = str(int(parts))
    from step1.external import mw_motor
    return importlib.reload(mw_motor)


def near_point(th):
    return math.hypot(*np.asarray(th["off"], float)[:2]) < 0.012


def taught(M, n=300, x=None, seed=1, good=near_point, verb="carry"):
    m = M.Motor(); rng = np.random.default_rng(seed); x = np.zeros(15) if x is None else x
    for _ in range(n):
        th = M.Motor.sample(verb, rng); m.feel(x, verb, th, 1.0 if good(th) else -1.0)
    return m, x


ok = True
M = motor(0)
m, x = taught(M)
r1, r2 = np.random.default_rng(7), np.random.default_rng(7)
a = [m.babble(x, "carry", r1) for _ in range(20)]
b = []
for _ in range(20):
    best = m.best_near(x, "carry", n=3)
    if not best or r2.random() < M.EXPLORE:
        b.append(M.Motor.sample("carry", r2))
    else:
        b.append(M.Motor.perturb("carry", best[int(r2.integers(len(best)))], r2))
same = all(np.allclose(p["off"], q["off"]) and p["clear"] == q["clear"] for p, q in zip(a, b))
print(f"a. off: play draws ways as before (the same random stream): {same}"); ok &= same

M = motor(1)
m, x = taught(M, n=200)
X, J, V = m._rows("carry")
J0 = np.array([M.Motor.parts(vb, th) for _, vb, th, _ in m.tried if vb == "carry"])
grown = np.allclose(J, J0) and len(V) == 200
del m.tried[:50]; m.feel(x, "carry", M.Motor.sample("carry", np.random.default_rng(9)), 1.0)
X2, J2, V2 = m._rows("carry")
trimmed = len(V2) == 151 and np.allclose(J2, np.array([M.Motor.parts(vb, th) for _, vb, th, _ in m.tried if vb == "carry"]))
print(f"b. on: rows grown try by try equal ones made at once ({grown}), after old tries went ({trimmed}): {grown and trimmed}")
ok &= grown and trimmed

M = motor(1)
m, x = taught(M)
rng = np.random.default_rng(5)
on = np.mean([near_point(g) for g in m.propose(x, "carry", rng, 300, lambda r: M.Motor.sample("carry", r))])
off = np.mean([near_point(M.Motor.sample("carry", rng)) for _ in range(300)])
c_ok = on > 3 * off and on > 0.5
print(f"c. on: grasps proposed near the thing's point {on:.0%} against {off:.0%} drawn blind: {c_ok}"); ok &= c_ok

M = motor(1)
m = M.Motor(); rng = np.random.default_rng(3)
xa, xb = np.zeros(15), np.zeros(15); xa[0] = 1.0; xb[1] = 3.0           # two things unlike each other
high = lambda th: np.asarray(th["off"])[2] > 0.02
low = lambda th: np.asarray(th["off"])[2] < 0.0
for i in range(600):
    th = M.Motor.sample("carry", rng)
    if i % 2:
        m.feel(xa, "carry", th, 1.0 if high(th) else -1.0)
    else:
        m.feel(xb, "carry", th, 1.0 if low(th) else -1.0)
pa = m.propose(xa, "carry", rng, 200, lambda r: M.Motor.sample("carry", r))
pb = m.propose(xb, "carry", rng, 200, lambda r: M.Motor.sample("carry", r))
d_ok = np.mean([high(g) for g in pa]) > np.mean([high(g) for g in pb]) + 0.3 and \
    np.mean([low(g) for g in pb]) > np.mean([low(g) for g in pa]) + 0.3
print(f"d. on: held high on the first thing {np.mean([high(g) for g in pa]):.0%} (the second {np.mean([high(g) for g in pb]):.0%}); "
      f"low on the second {np.mean([low(g) for g in pb]):.0%} (the first {np.mean([low(g) for g in pa]):.0%}): {d_ok}"); ok &= d_ok

ths = [M.Motor.sample("carry", rng) for _ in range(20)]
v0 = m.parts_value(xa, "carry", ths)
st = pickle.loads(pickle.dumps(m))
e_ok = "_mparts" not in st.__dict__ and np.allclose(st.parts_value(xa, "carry", ths), v0)
print(f"e. a saved motor gut carries no cache, and its values come back the same: {e_ok}"); ok &= e_ok

M = motor(1)
m, x = taught(M, n=20000)
t0 = time.time(); m.propose(x, "carry", rng, 200, lambda r: M.Motor.sample("carry", r)); dt = time.time() - t0
f_ok = dt < 30.0
print(f"f. on: 200 proposals after 20,000 tries in {dt:.1f} s: {f_ok}"); ok &= f_ok
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
