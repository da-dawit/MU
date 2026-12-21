"""Where MU loses its points (OBS 5.289; from saved tests, nothing simulated).

  python scripts/analyze_failure_budget.py [results/box_f]

Each test world falls into one bucket by what its record says happened. Per task: the share of worlds, their mean last
fractional success, and the share of all the points lost that they account for (1 - last, summed):
- finished: last >= 0.9;
- never lifted: the block never left its rest (only for tasks whose goal needs it: reported for all);
- never near: lifted, but never within 2 cm of its goal (near_goal);
- reached, then lost: within 2 cm of its goal at some step, yet last < 0.9.
"What if" is the score if every reached-then-lost world ended as the finished ones of its task do.
"""
import glob, json, os, sys
import numpy as np

TASKS = ("picking", "pushing", "pick_and_place", "stacking2")
ARMS = (("JDV2", "cw5_jd_tests", "development, felt judge"), ("PV2", "cw5_practised_v2", "development, no judge"),
        ("CNEW", "cw5_cf_new", "fresh worlds, felt judge"), ("CNEW2", "cw5_cf2_new", "fresh worlds, felt judge"))
root = sys.argv[1] if len(sys.argv) > 1 else "results/box_f"
for tag, d_, what in ARMS:
    print(f"\n{tag} ({what})")
    for task in TASKS:
        fs = sorted(glob.glob(os.path.join(root, d_, "tests", f"think_{task}_{tag}_s*.json")))
        if not fs:
            continue
        L, N, R = [], [], []
        for f in fs:
            for p, v in json.load(open(f)).items():
                if isinstance(v, dict) and "last" in v:
                    L += v["last"]; N += v["near_goal"]; R += v["max_rise"]
        L, N, R = map(lambda x: np.asarray(x, float), (L, N, R))
        done = L >= 0.9; lost = ~done & (N <= 0.02); low = ~done & (N > 0.02) & (R < 0.005); far = ~done & (N > 0.02) & (R >= 0.005)
        tot = (1 - L).sum(); top = L[done].mean() if done.any() else 1.0
        cells = []
        for nm, m in (("finished", done), ("reached, then lost", lost), ("never near", far), ("never lifted", low)):
            cells.append(f"{nm} {m.mean():.2f} (mean {L[m].mean() if m.any() else float('nan'):.2f}, {(1 - L[m]).sum() / tot:.0%} of the loss)")
        print(f"  {task:15s} {L.mean():.3f} | " + " | ".join(cells) + f" | if reached-then-lost finished: {np.where(lost, top, L).mean():.3f}")
