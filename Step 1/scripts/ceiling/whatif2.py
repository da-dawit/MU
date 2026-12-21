"""Per-protocol stage chains (benchmark averages protocols with equal weight), stage improvements Delta, and recovery
with m beta-binomial retries (first attempt = the chain with Delta; failure value = the chain's failure mix)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import tests
from whatif import chain, M_of, fail_mix, solve
ICC = {"pick_and_place": 0.364, "picking": 0.345, "pushing": 0.621, "stacking2": 0.419}
def Fb(q, m, rho):
    q = min(max(q, 1e-9), 1 - 1e-9); s = 1 / rho - 1; a, b = q * s, (1 - q) * s
    return 1 - np.prod([(b + j) / (a + b + j) for j in range(m)])
def chains(arm, task, prots):
    d = tests(arm, task); out = []
    for p in prots:
        s = d["prot"] == p
        if s.any():
            out.append(chain(d, task, s)[:2])
    return out, chain(d, task, np.ones(len(d["last"]), bool))[2]
def M_all(CH, D=0.0, m=1, rho=0.4, j=None, r=None):
    vals = []
    for p, v in CH:
        if r is not None:
            p2 = 1 - (1 - p) * (1 - r)
        else:
            p2 = np.minimum(p + (D if j is None else D * (np.arange(len(p)) == j)), 1.0)
        if m == 1:
            vals.append(M_of(p2, v))
        else:
            q = float(np.prod(p2)); F = Fb(q, m, rho); vals.append(F * v[-1] + (1 - F) * fail_mix(p2, v))
    return float(np.mean(vals))
CASES = [("pick_and_place", "P0-P4", ["P0", "P1", "P2", "P3", "P4"], [0.751, 0.9]),
         ("pick_and_place", "all 12", [f"P{i}" for i in range(12)], [0.400, 0.751, 0.9]),
         ("stacking2", "all 11", ["P0", "P1", "P2"] + [f"P{i}" for i in range(4, 12)], [0.330, 0.9]),
         ("stacking2", "paper P0-P4", ["P0", "P1", "P2", "P4", "P5"], [0.440, 0.9]),
         ("picking", "all 12", [f"P{i}" for i in range(12)], [0.9]), ("pushing", "all 12", [f"P{i}" for i in range(12)], [0.9])]
for arm in ("PV2", "JDV2"):
    for task, label, prots, targets in CASES:
        CH, names = chains(arm, task, prots); rho = ICC[task]
        base = M_all(CH)
        rec = ", ".join(f"m={m} {M_all(CH, m=m, rho=rho):.3f}" for m in (2, 3, 4))
        print(f"\n[{arm}] {task} {label}: chain mean {base:.3f}; recovery only: {rec}")
        for T in targets:
            out = []
            for m in (1, 2, 3, 4):
                D = solve(lambda x: M_all(CH, D=x, m=m, rho=rho), T)
                out.append(f"m={m}: +{D:.3f}" if D is not None else f"m={m}: impossible")
            r = solve(lambda x: M_all(CH, r=x), T)
            single = []
            for j, n in enumerate(names):
                if n == "lift" and task in ("pick_and_place",):
                    continue
                Dj = solve(lambda x: M_all(CH, D=x, j=j), T)
                single.append(f"{n} alone +{Dj:.3f}" if Dj is not None else f"{n} alone impossible (max {M_all(CH, D=1.0, j=j):.3f})")
            print(f"   target {T}: uniform per-stage Delta needed with " + "; ".join(out) + f" | or cut every stage's failure by {r:.0%}" + " | " + "; ".join(single))
