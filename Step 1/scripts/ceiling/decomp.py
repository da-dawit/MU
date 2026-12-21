"""Part 1: P(finish) = sum_k P(A=k) P(finish|A=k), and the episode-level stage funnel, per task and arm."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import tests, TASKS

def boot_ci(x, B=2000, seed=0):
    x = np.asarray(x, float); r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (B, len(x)))].mean(1); return np.percentile(m, [2.5, 97.5])

def stages(d, task):
    """Episode-level funnel: list of (name, mask_reached) in order; the finished mask last."""
    L, N, R, lif = d["last"], d["near_goal"], d["max_rise"], d["lifted"]
    F = L >= 0.9
    reach = (N <= 0.02) | F
    if task == "pushing":
        return [("reach<=2cm", reach), ("finish", F)]
    if task == "picking":
        return [("lift", lif | F), ("reach<=2cm", reach & (lif | F)), ("finish", F)]
    if task == "pick_and_place":
        high = (R >= 0.065) | F
        return [("lift", lif | F), ("clear wall (rise>=6.5cm)", high & (lif | F)), ("reach<=2cm", reach & high & (lif | F)), ("finish", F)]
    if task == "stacking2":
        # block 1 at its goal is not logged per world; 'reach' = some plan's block came within 2 cm of its goal
        return [("lift", lif | F), ("reach<=2cm (any block)", reach & (lif | F)), ("finish (both)", F)]

for arm in ("PV2", "JDV2", "CNEW", "CNEW2"):
    for task in TASKS:
        d = tests(arm, task)
        if d is None:
            continue
        L, A = d["last"], d["attempts"]; F = L >= 0.9; n = len(L)
        lo, hi = boot_ci(L)
        print(f"\n[{arm}] {task}: n={n}, mean last {L.mean():.3f} [{lo:.3f},{hi:.3f}], finished {F.mean():.3f}")
        row = []
        for k, m in (("0", A == 0), ("1", A == 1), ("2", A == 2), ("3", A == 3), ("4", A == 4), ("5", A == 5), ("6+", A >= 6)):
            if m.any():
                row.append(f"A={k}: P {m.mean():.3f}, P(fin|A) {F[m].mean():.3f}, E[L|A] {L[m].mean():.3f}, contrib fin {(F & m).mean():.3f}")
        print("   " + "\n   ".join(row))
        print(f"   check: sum contrib = {sum((F & m).mean() for m in (A <= 1, A == 2, A == 3, A == 4, A == 5, A >= 6)):.3f}")
        st = stages(d, task); prev = np.ones(n, bool); out = []
        for nm, m in st:
            out.append(f"{nm}: {m.mean():.3f} (cond {m[prev].mean() if prev.any() else float('nan'):.3f})"); prev = m
        print("   funnel: " + " -> ".join(out))
        # terminal-state values
        names = [s[0] for s in st]; masks = [s[1] for s in st]
        term = [(f"failed before {names[0]}", ~masks[0])] + [(f"failed at {names[i+1]}", masks[i] & ~masks[i + 1]) for i in range(len(masks) - 1)] + [("finished", masks[-1])]
        print("   terminal states: " + "; ".join(f"{nm} P {m.mean():.3f} v {L[m].mean() if m.any() else float('nan'):.3f}" for nm, m in term))
        # P0-P4 subset
        p04 = np.isin(d["prot"], ["P0", "P1", "P2", "P3", "P4"])
        if task == "stacking2":
            p04 = np.isin(d["prot"], ["P0", "P1", "P2", "P4", "P5"])   # paper P0-P4 = code P0,P1,P2,P4,P5
        prev = np.ones(n, bool) & p04; out = []
        for nm, m in st:
            out.append(f"{nm}: {(m & p04).sum() / p04.sum():.3f} (cond {m[prev].mean():.3f})"); prev = m & p04
        print(f"   P0-P4 (paper labels): mean {L[p04].mean():.3f}, fin {F[p04].mean():.3f}; funnel " + " -> ".join(out))
        term4 = [(nm, m & p04) for nm, m in term]
        print("   P0-P4 terminal: " + "; ".join(f"{nm} P {m.sum() / p04.sum():.3f} v {L[m].mean() if m.any() else float('nan'):.3f}" for nm, m in term4))
