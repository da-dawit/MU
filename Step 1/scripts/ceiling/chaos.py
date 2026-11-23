"""Part 3b: sensitivity of the outcome to the squeeze (chaos probe, life 0, 16 worlds a task)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import ROOT
d = json.load(open(os.path.join(ROOT, "cw5_grasp", "probe", "chaos_s0.json")))
dl = np.array(d["nudge"])
for task, v in d["tasks"].items():
    y0 = np.array([w["same"][0] for w in v["worlds"]]); Yn = np.array([w["nudged"] for w in v["worlds"]])   # (16, 8)
    dep = np.array([w["depth"] for w in v["worlds"]])
    dY = np.abs(Yn - y0[:, None])
    print(f"\n{task}: 16 worlds, base squeeze median {np.median(dep) * 1000:.1f} mm; identical copies all equal: {v['identical_all_equal']}")
    print("  delta (%):          " + " ".join(f"{x * 100:5.1f}" for x in dl))
    print("  mean |dy|:          " + " ".join(f"{x:5.3f}" for x in dY.mean(0)))
    print("  P(|dy|>0.05):       " + " ".join(f"{x:5.2f}" for x in (dY > 0.05).mean(0)))
    print("  P(fin flips @0.9):  " + " ".join(f"{x:5.2f}" for x in ((Yn >= 0.9) != (y0[:, None] >= 0.9)).mean(0)))
    lo, hi = dY[:, :4].mean(), dY[:, 4:].mean()
    print(f"  mean |dy| for delta 0.1-0.4%: {lo:.3f}; 0.5-0.8%: {hi:.3f}  (linear scaling would give a ratio {dl[4:].mean() / dl[:4].mean():.1f}; observed {hi / max(lo, 1e-9):.2f})")
    sd = Yn.std(1).mean()
    print(f"  SD over nudges {sd:.3f}; SD of delta {dl.std():.4f}; effective |dy/dln(squeeze)| if smooth = {sd / dl.std():.0f} per unit ln-squeeze ({sd / dl.std() / 100:.2f} per 1%)")
    # absolute perturbation of the squeeze in micrometres
    print(f"  smallest perturbation: {dl[0] * np.median(dep) * 1e6:.1f} um of squeeze depth (median); largest {dl[-1] * np.median(dep) * 1e6:.0f} um")
    # worlds whose outcome changes under the smallest nudge
    ch = dY[:, 0] > 0.05
    print(f"  worlds changed (>0.05) by the smallest nudge: {ch.sum()}/16; worlds changed by any nudge: {(dY.max(1) > 0.05).sum()}/16; worlds never changed: {(dY.max(1) <= 0.05).sum()}")
    # correlation across worlds between base and nudged outcomes
    r = [np.corrcoef(y0, Yn[:, j])[0, 1] for j in range(len(dl))]
    print("  corr(y0, y(delta)) across worlds: " + " ".join(f"{x:.2f}" for x in r))
