"""Recovery ceiling per protocol: first-attempt finish p1_P = P(fin, A<=1 | P); m retries each a fresh first try with
the world's own chance (beta-binomial, within-protocol ICC from the choice probe); mean frac success
M = F v_fin + (1 - F) v_fail with the protocol's own failure value. Averaged over protocols (equal weight, as the benchmark)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import tests
ICC = {"pick_and_place": 0.364, "picking": 0.345, "pushing": 0.621, "stacking2": 0.419}
def Fb(q, m, rho):
    if q <= 0: return 0.0
    if q >= 1: return 1.0
    s = 1 / rho - 1; a, b = q * s, (1 - q) * s
    return 1 - np.prod([(b + j) / (a + b + j) for j in range(m)])
for arm in ("PV2", "JDV2"):
    for task in ("pick_and_place", "picking", "pushing"):
        d = tests(arm, task); L = d["last"]; F = L >= 0.9; A = d["attempts"]
        P04 = ["P0", "P1", "P2", "P3", "P4"]
        for label, ps in (("all 12", sorted(set(d["prot"]), key=lambda s: int(s[1:]))), ("P0-P4", P04)):
            rows = {m: [] for m in (1, 2, 3, 4)}; rows_h = {m: [] for m in (1, 2, 3, 4)}; fin = {m: [] for m in (1, 2, 3, 4)}; obs = []
            for p in ps:
                s = d["prot"] == p; q = (F & (A <= 1) & s).sum() / s.sum()
                vf = L[s & F].mean() if (s & F).any() else 0.98; vx = L[s & ~F].mean() if (s & ~F).any() else 0.0
                obs.append(L[s].mean())
                for m in rows:
                    Fm = Fb(q, m, ICC[task]); rows[m].append(Fm * vf + (1 - Fm) * vx); fin[m].append(Fm)
                    Fh = 1 - (1 - q) ** m; rows_h[m].append(Fh * vf + (1 - Fh) * vx)
            print(f"[{arm}] {task} {label}: observed {np.mean(obs):.3f}; recovery as good as a first try, per protocol beta "
                  + ", ".join(f"m={m} {np.mean(rows[m]):.3f} (fin {np.mean(fin[m]):.3f})" for m in rows)
                  + " | homogeneous " + ", ".join(f"m={m} {np.mean(rows_h[m]):.3f}" for m in rows_h))
