"""Bootstrap CIs (over worlds) for the key choice-probe and recovery quantities, and per-life spread of recovery."""
import os, sys
import numpy as np
from math import comb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import choice, tests
from variance import nested, gains
rng = np.random.default_rng(1)
def retry(Yb, m):
    n = Yb.shape[1]; s = Yb.sum(1); return np.mean([1 - comb(n - int(si), m) / comb(n, m) for si in s])
for task in ("pick_and_place", "picking", "pushing", "stacking2"):
    Y, L, *_ = choice(task); W = len(Y)
    stats = []
    for b in range(500):
        y = Y[rng.integers(0, W, W)]; g = gains(y); sw, sk, sc = nested(y)
        yb = (y >= 0.9).reshape(len(y), -1).astype(float)
        stats.append([g["loo"] - g["random"], g["plug"] - g["random"], g["best16"] - g["random"], sk / (sk + sc), retry(yb, 2), retry(yb, 4)])
    lo, hi = np.percentile(stats, [2.5, 97.5], 0)
    names = ["oracle-of-kind LOO gain", "plug-in gain", "best-of-16 gain", "kind share within world", "finish m=2", "finish m=4"]
    print(task + ": " + "; ".join(f"{n} [{a:+.3f}, {b:+.3f}]" for n, a, b in zip(names, lo, hi)))
# recovery in the tests, per life: P(fin | A>=2)
for arm in ("PV2", "JDV2"):
    for task in ("pick_and_place", "picking", "pushing"):
        d = tests(arm, task); F = d["last"] >= 0.9; A = d["attempts"]
        per = [F[(A >= 2) & (d["life"] == l)].mean() for l in range(5)]
        per1 = [F[(A <= 1) & (d["life"] == l)].mean() for l in range(5)]
        print(f"[{arm}] {task}: P(fin|A>=2) by life " + " ".join(f"{x:.2f}" for x in per) + " | P(fin|A<=1) by life " + " ".join(f"{x:.2f}" for x in per1))
