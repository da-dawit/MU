"""Part 2: what-if ceilings. Stage chain M(p) = sum_i P(terminal i) v_i; recovery with m attempts (homogeneous and
beta-binomial with the choice probe's between-world ICC); minimal stage improvements for each target."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import tests

ICC = {"pick_and_place": 0.364, "picking": 0.345, "pushing": 0.621, "stacking2": 0.419}   # variance.py, finish (y>=0.9); stacking2 uses its y>=0.4 ICC 0.422 ~ same

def chain(d, task, sub):
    L, N, R, lif = d["last"][sub], d["near_goal"][sub], d["max_rise"][sub], d["lifted"][sub]
    F = L >= 0.9; reach = (N <= 0.02) | F
    if task == "pick_and_place":
        ms = [lif | F, ((R >= 0.065) | F), reach, F]; names = ["lift", "clear wall", "reach 2cm", "place >=0.9"]
    elif task == "stacking2":
        ms = [lif | F, reach, F]; names = ["lift", "reach 2cm (block 1)", "both placed"]
    elif task == "picking":
        ms = [lif | F, reach, F]; names = ["lift", "reach 2cm", "hold >=0.9"]
    else:
        ms = [reach, F]; names = ["reach 2cm", "settle >=0.9"]
    cum = np.ones(len(L), bool); p, v = [], []
    for m in ms:
        m = m & cum
        p.append(m.sum() / max(cum.sum(), 1)); v.append(L[cum & ~m].mean() if (cum & ~m).any() else 0.0); cum = m
    v.append(L[cum].mean())
    return np.array(p), np.array(v), names, L.mean()

def M_of(p, v):
    reach = np.cumprod(np.r_[1.0, p])            # P(reached stage i) for i = 0..n
    P_term = np.r_[reach[:-1] * (1 - p), reach[-1]]
    return float(P_term @ v)

def fail_mix(p, v):
    reach = np.cumprod(np.r_[1.0, p]); P_term = reach[:-1] * (1 - p)
    return float(P_term @ v[:-1] / max(P_term.sum(), 1e-12))

def F_m(q, m, rho=None):
    if rho is None or rho <= 0:
        return 1 - (1 - q) ** m
    s = 1 / rho - 1; a, b = q * s, (1 - q) * s
    return 1 - np.prod([(b + j) / (a + b + j) for j in range(m)])

def M_rec(p, v, m, rho):
    q = float(np.prod(p)); F = F_m(q, m, rho)
    return F * v[-1] + (1 - F) * fail_mix(p, v)

def solve(fun, target, lo=0.0, hi=1.0):
    if fun(hi) < target:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fun(mid) < target else (lo, mid)
    return hi

add = lambda p, D, j=None: np.minimum(p + (D if j is None else D * (np.arange(len(p)) == j)), 1.0)
rel = lambda p, r: 1 - (1 - p) * (1 - r)

CASES = [("pick_and_place", "P0-P4", ["P0", "P1", "P2", "P3", "P4"], [0.751, 0.9]),
         ("pick_and_place", "all 12", None, [0.376, 0.400, 0.751, 0.9]),
         ("stacking2", "all 11", None, [0.329, 0.330, 0.9]),
         ("stacking2", "P0-P4 (paper)", ["P0", "P1", "P2", "P4", "P5"], [0.440, 0.9]),
         ("picking", "all 12", None, [0.9]), ("pushing", "all 12", None, [0.9])]
for arm in ("PV2", "JDV2"):
    for task, label, prots, targets in CASES:
        d = tests(arm, task); sub = np.ones(len(d["last"]), bool) if prots is None else np.isin(d["prot"], prots)
        p, v, names, obs = chain(d, task, sub); rho = ICC[task]
        q = np.prod(p)
        print(f"\n[{arm}] {task} {label}: observed mean {obs:.3f} (chain {M_of(p, v):.3f}); stages " + ", ".join(f"{n} {x:.3f}" for n, x in zip(names, p))
              + f"; values fail->fin " + " ".join(f"{x:.3f}" for x in v) + f"; q=prod {q:.3f}")
        # recovery alone
        rec = []
        for m in (2, 3, 4, 6):
            rec.append(f"m={m}: hom {M_rec(p, v, m, None):.3f} / beta {M_rec(p, v, m, rho):.3f}")
        print("   recovery as good as a first try (mean frac success): " + "; ".join(rec) + f"   [finish: m=4 hom {F_m(q, 4):.3f}, beta {F_m(q, 4, rho):.3f}]")
        for T in targets:
            out = []
            D = solve(lambda x: M_of(add(p, x), v), T); out.append(f"uniform +D {D:.3f}" if D is not None else "uniform: impossible")
            r = solve(lambda x: M_of(rel(p, x), v), T); out.append(f"cut every stage's failure by {r:.0%}" if r is not None else "")
            for j, n in enumerate(names):
                if p[j] > 0.995:
                    continue
                Dj = solve(lambda x: M_of(add(p, x, j), v), T)
                out.append(f"{n} alone +{Dj:.3f} (to {p[j] + Dj:.3f})" if Dj is not None else f"{n} alone: impossible (max {M_of(add(p, 1, j), v):.3f})")
            for m in (2, 3, 4):
                Dm = solve(lambda x: M_rec(add(p, x), v, m, rho), T)
                out.append(f"with m={m} beta retries uniform +D {Dm:.3f}" if Dm is not None else f"m={m}: impossible")
            print(f"   target {T}: " + " | ".join(o for o in out if o))
        if task == "stacking2":
            # destruction lever: the worlds whose block reached but task not finished keep the retained value
            L = d["last"][sub]; N = d["near_goal"][sub]; F = L >= 0.9; reach = ((N <= 0.02) | F) & (d["lifted"][sub] | F)
            rl = reach & ~F; keep_v = L[rl & (L >= 0.4)].mean()
            Mk = np.where(rl, np.maximum(L, keep_v), L).mean()
            print(f"   'never undo block 1' (reached-not-finished worlds keep {keep_v:.3f}): mean {obs:.3f} -> {Mk:.3f}")
