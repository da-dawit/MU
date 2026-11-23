"""OBS 5.288's exploratory check, from saved records: the other-task judge with only tries whose estimated grips fall
within play's draws, against the firmest-grip rule, and how its value relates to the squeeze.

  python scripts/analyze_contact_clean.py
"""
import os, sys, numpy as np
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import analyze_contact_transfer as C
A = C.A; root = "results/box_f"; probe = root + "/cw5_grasp/probe"
files = [probe + "/choice_scene_s0.json"] + [probe + f"/choice_dp_s{s}.json" for s in range(1, 5)]
def rk(x): return np.argsort(np.argsort(x))
out = {t: dict(clean=[], firm=[], rho=[], bad=[]) for t in A.TASKS}
for s, f in enumerate(files):
    L = A.life_data(f); T = {t: C.tries(f"{root}/cw5_grasp/grasp/G_s{s}/{t}.npz")[0] for t in A.TASKS}
    al = np.concatenate(list(T.values())); kd, kr = 0.949 / (np.median(al[:, 1]) * 100), 3.16 / (np.median(al[:, 2]) * 1000)
    X_ = {}
    for t in A.TASKS:
        a = T[t]; x = np.stack([a[:, 0], a[:, 1] * 100 * kd, a[:, 2] * 1000 * kr, a[:, 3], a[:, 4], a[:, 5]], 1)
        ok = (x[:, 1] >= 0.3) & (x[:, 1] <= 3.0) & (x[:, 2] >= 1) & (x[:, 2] <= 10) & (x[:, 0] >= 0.1) & (x[:, 0] <= 0.7)      # within play's draws
        out[t]["bad"].append(1 - ok.mean()); X_[t] = x[ok]
    for t in A.TASKS:
        Xo = np.concatenate([X_[u] for u in A.TASKS if u != t]); Xc, Yc = L[t]; Q = Xc[..., C.COLS].reshape(-1, 5)
        P = A.knn(Xo[:, :5], Xo[:, 5], Q).reshape(-1, 16); idx = np.arange(len(Yc)); d = Xc[..., A.N.index("depth_cm")]
        out[t]["clean"].append(np.array([Yc[i, P[i] >= P[i].max() - 1e-9].mean() - Yc[i].mean() for i in idx]))
        out[t]["firm"].append(Yc[idx, d.argmax(1)] - Yc.mean(1))
        out[t]["rho"].append(np.nanmean([np.corrcoef(rk(P[i]), rk(d[i]))[0, 1] for i in idx if np.std(P[i]) > 0 and np.std(d[i]) > 0]))
print("exploratory: only tries whose estimates fall within play's draws; judge from other tasks")
for t in A.TASKS:
    r = out[t]
    print(f"{t:15s} tries dropped {np.mean(r['bad']):.2f} | choice {A.show(np.concatenate(r['clean']))} | firmest rule {A.show(np.concatenate(r['firm']))} | judge's value vs squeeze, within a world, Spearman {np.mean(r['rho']):+.2f}")
