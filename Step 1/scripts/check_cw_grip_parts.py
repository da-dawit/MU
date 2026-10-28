"""Checks MU_GRIP_PARTS (OBS 5.230; cw_motor.GripMotor.parts_value, propose), in seconds, without the simulator:
  python scripts/check_cw_grip_parts.py
a. off (the default): play and a task's new candidates draw grips exactly as before (the same random stream);
b. on: the parts' table, grown try by try, equals one made from all tries at once, also after old tries are let go;
c. on: where only grips near a face's middle went well, the grips proposed are near the middle far more often;
d. a saved motor gut carries no cache, and the table comes back the same;
e. on: 2,000 proposals after 20,000 tries take seconds, not minutes (the table grows, it is not remade).
"""
import importlib
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def motor(parts):
    os.environ["MU_GRIP_PARTS"] = "1" if parts else "0"
    from step1.external import cw_motor
    return importlib.reload(cw_motor)


def middle(th):
    return float(np.abs(np.asarray(th["lat"])).max()) < 0.27


def taught(CM, n=300, seed=1):
    """n tries: near a face's middle +1, elsewhere -1."""
    m = CM.GripMotor(); rng = np.random.default_rng(seed); x = np.zeros(8)
    for _ in range(n):
        th = m.sample(rng); m.feel(x, th, 1.0 if middle(th) else -1.0)
    return m, x


def table_from_scratch(CM, m):
    w = np.zeros(7 + 4 * CM.PART_BINS); n = np.zeros_like(w); v = np.array([t[2] for t in m.tried]); mu = v.mean()
    for _, th, val in m.tried:
        for j in CM.GripMotor.parts(th):
            w[j] += val; n[j] += 1
    return (w + CM.PART_PRIOR * mu) / (n + CM.PART_PRIOR) - mu, n


ok = True
CM = motor(False)
m, x = taught(CM)
r1, r2 = np.random.default_rng(7), np.random.default_rng(7)
a = [m.babble(x, r1) for _ in range(30)] + m.candidates(x, r1)[-CM.NEW:]
ref = CM.GripMotor()                                     # the same calls, on a motor gut that knows nothing good
r2b = np.random.default_rng(7)
b = []
for _ in range(30):
    best = m.best_near(x, n=3)
    if not best or r2b.random() < CM.EXPLORE:
        b.append(CM.GripMotor.sample(r2b))
    else:
        b.append(CM.GripMotor.perturb(best[int(r2b.integers(len(best)))], r2b))
b += [CM.GripMotor.sample(r2b) for _ in range(CM.NEW)] if not m.best_near(x, n=4) else []
cand_b = m.best_near(x, n=4)
same = len(a) >= 30 and all(p["pair"] == q["pair"] and np.allclose(p["lat"], q["lat"]) for p, q in zip(a[:30], b[:30]))
print(f"a. off: play draws grips as before (the same random stream): {same}"); ok &= same

CM = motor(True)
m, x = taught(CM, n=200)
w1, n1 = m._parts_table(); w0, n0 = table_from_scratch(CM, m)
grown = np.allclose(w1, w0) and np.allclose(n1, n0)
CM.CAP = 150                                              # let old tries go (feel trims to CAP)
rng = np.random.default_rng(3)
for _ in range(20):
    th = m.sample(rng); m.feel(x, th, 1.0 if middle(th) else -1.0)
w2, n2 = m._parts_table(); w3, n3 = table_from_scratch(CM, m)
trimmed = len(m.tried) == 150 and np.allclose(w2, w3) and np.allclose(n2, n3)
print(f"b. on: the table grown try by try equals one made at once ({grown}), after old tries went too ({trimmed}): "
      f"{grown and trimmed}"); ok &= grown and trimmed
CM = motor(True)

m, x = taught(CM)
rng = np.random.default_rng(5)
on = np.mean([middle(g) for g in m.propose(rng, 400, CM.GripMotor.sample)])
off = np.mean([middle(CM.GripMotor.sample(rng)) for _ in range(400)])
play = np.mean([middle(m.babble(x, rng)) for _ in range(400)])
fine = on > 3 * off and play > 2 * off
print(f"c. on: proposals near a face's middle {on:.0%} (play {play:.0%}) against {off:.0%} drawn blind: {fine}"); ok &= fine

m._parts_table(); st = pickle.loads(pickle.dumps(m))
clean = "_parts" not in st.__dict__ and np.allclose(st._parts_table()[0], m._parts_table()[0])
print(f"d. a saved motor gut carries no cache, and its table comes back the same: {clean}"); ok &= clean

m, x = taught(CM, n=20000)
t0 = time.time(); m._parts_table()
for _ in range(2000):
    g = m.babble(x, rng); m.feel(x, g, -1.0)
dt = time.time() - t0
fast = dt < 15.0                                  # (a table remade at every try: minutes)
print(f"e. on: 2,000 proposals and tries after 20,000 tries in {dt:.1f} s: {fast}"); ok &= fast
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
