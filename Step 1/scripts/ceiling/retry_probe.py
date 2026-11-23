"""Retry-until-finished on the probe worlds: each retry a fresh candidate of the same initial world (random, or copies
of the kind chosen by the other copies). Final value = first finishing candidate's value, else the m-th candidate's."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import choice, TASKS
rng = np.random.default_rng(0)
def beta_F(p, rho, m):
    s = 1 / rho - 1; a, b = p * s, (1 - p) * s
    return 1 - np.prod([(b + j) / (a + b + j) for j in range(m)])
for task in TASKS:
    Y, L, *_ = choice(task); W = len(Y); y = Y.reshape(W, -1); thr = 0.9
    res = {}
    for m in (1, 2, 3, 4, 6, 16):
        vals, fins = [], []
        for _ in range(200):
            perm = np.argsort(rng.random((W, 16)), 1)[:, :m]; s = np.take_along_axis(y, perm, 1)
            hit = s >= thr; first = np.where(hit.any(1), hit.argmax(1), m - 1)
            vals.append(s[np.arange(W), first].mean()); fins.append(hit.any(1).mean())
        res[m] = (np.mean(vals), np.mean(fins))
    p = (y >= thr).mean(); pw = (y >= thr).mean(1); rho = max(pw.var(ddof=1) - p * (1 - p) / 16, 0) / (p * (1 - p))
    # chosen kind (by LOO on 3 copies), then re-rolls among... only 4 copies exist: m<=4 using the chosen kind's copies in random order
    kv = []
    for m in (1, 2, 3, 4):
        v_ = []
        for _ in range(200):
            c_out = rng.integers(0, 4, W)
            sel = np.array([np.argmax(np.delete(Y[w], c_out[w], 1).mean(1)) for w in range(W)])
            cop = np.argsort(rng.random((W, 4)), 1)[:, :m]; s = Y[np.arange(W)[:, None], sel[:, None], cop]
            hit = s >= thr; first = np.where(hit.any(1), hit.argmax(1), m - 1); v_.append(s[np.arange(W), first].mean())
        kv.append(np.mean(v_))
    print(f"{task}: p={p:.3f}, ICC={rho:.3f}; random retries (mean frac / finish): " + "; ".join(f"m={m} {v:.3f}/{f:.3f}" for m, (v, f) in res.items())
          + f" | beta model finish m=2,4,16: {beta_F(p, rho, 2):.3f}, {beta_F(p, rho, 4):.3f}, {beta_F(p, rho, 16):.3f}"
          + f" | best-kind (chosen by its other copies; in-sample for m>1) re-rolls m=1..4: " + ", ".join(f"{x:.3f}" for x in kv))
