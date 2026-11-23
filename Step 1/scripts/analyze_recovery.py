"""Does MU recover from a failed try? (OBS 5.289; from saved tests, nothing simulated.)

  python scripts/analyze_recovery.py [results/box_f]

Per task: the share of worlds finished (last >= 0.9) on the first attempt and after more; and what recovery would be
worth: if each further attempt were as likely to finish as the first, the finished share with up to three attempts.
Another arm: python scripts/analyze_recovery.py results/box_g RSV2 cw5_rs
"""
import glob, json, os, sys
import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "results/box_f"
arms = ((sys.argv[2], sys.argv[3]),) if len(sys.argv) > 3 else (("JDV2", "cw5_jd_tests"), ("PV2", "cw5_practised_v2"))
for tag, d_ in arms:
    print(tag)
    for task in ("picking", "pushing", "pick_and_place", "stacking2"):
        A, L = [], []
        for f in glob.glob(os.path.join(root, d_, "tests", f"think_{task}_{tag}_s*.json")):
            for p, v in json.load(open(f)).items():
                if isinstance(v, dict) and "last" in v:
                    A += v["attempts"]; L += v["last"]
        A, L = np.asarray(A), np.asarray(L, float); done = L >= 0.9; one = A == 1; many = A >= 2
        p1 = (done & one).mean()
        print(f"  {task:15s} one attempt: {one.mean():.2f} of worlds, {done[one].mean():.2f} of them finished | more than one: {many.mean():.2f} of worlds, "
              f"{done[many].mean():.2f} finished, mean last {L[many].mean():.2f} | finished in all {done.mean():.2f}; with three tries as good as the first: {1 - (1 - p1) ** 3:.2f}")
