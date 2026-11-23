"""Attempt timing and first-attempt phase funnel from the step logs (CW_STEP_LOG=2; life 0/3, 3 worlds a protocol)."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import ROOT
APPROACH, CLOSE, LIFT, CARRY, LOWER, RELEASE, DONE = range(7)
NAMES = ["APPROACH", "CLOSE", "LIFT", "CARRY", "LOWER", "RELEASE", "DONE"]
for d_, task in (("cw5_dx_pp", "pick_and_place"), ("cw5_dx_picking", "picking"), ("cw5_dx_pushing", "pushing")):
    segs, firsts, n_w, fin_t, A_ = [], [], 0, [], []
    for f in sorted(glob.glob(os.path.join(ROOT, d_, "tests", "think_*.json"))):
        for p, q in json.load(open(f)).items():
            if not (isinstance(q, dict) and "steps" in q):
                continue
            st = np.asarray(q["steps"], float)
            if st.ndim != 3 or st.shape[2] < 30:
                continue
            T = st.shape[0]
            for w in range(st.shape[1]):
                n_w += 1
                ph = st[:, w, 0].astype(int); fs = st[:, w, 1]
                # attempt boundaries: a DONE step followed by a non-DONE step (a new adoption)
                starts = [0] + [t + 1 for t in range(T - 1) if ph[t] == DONE and ph[t + 1] != DONE]
                ends = starts[1:] + [T]
                A_.append(len(starts))
                hit = np.flatnonzero(fs >= 0.9)
                fin_t.append(hit[0] if len(hit) else -1)
                for k, (s, e) in enumerate(zip(starts, ends)):
                    seg = ph[s:e]; top = int(seg[seg != DONE].max()) if (seg != DONE).any() else DONE
                    drops = int(np.sum((seg[1:] == APPROACH) & np.isin(seg[:-1], [LIFT, CARRY])))
                    fin_in = bool((fs[s:e] >= 0.9).any())
                    rec = dict(k=k, dur=e - s, top=top, drops=drops, fin=fin_in, start=s, end_fs=float(fs[e - 1]))
                    segs.append(rec)
                    if k == 0:
                        firsts.append(rec)
    if not segs:
        continue
    du = np.array([s["dur"] for s in segs]); k = np.array([s["k"] for s in segs]); fin = np.array([s["fin"] for s in segs])
    T = 500 if task == "pick_and_place" else 250
    fd = np.array([s["dur"] for s in firsts]); ff = np.array([s["fin"] for s in firsts])
    ft = np.array(fin_t)
    print(f"\n{task}: {n_w} logged worlds, episode {T} steps; attempts/world mean {np.mean(A_):.2f}")
    print(f"  first attempt: finished in it {ff.mean():.2f}; duration median {np.median(fd):.0f} (finished {np.median(fd[ff]) if ff.any() else float('nan'):.0f}, failed-and-ended {np.median(fd[(~ff) & (fd < T)]) if ((~ff) & (fd < T)).any() else float('nan'):.0f}); failed first attempts that ran to the episode end: {np.mean(fd[~ff] >= T) if (~ff).any() else float('nan'):.2f}")
    print(f"  time to finish (steps, worlds that finished): median {np.median(ft[ft >= 0]):.0f}, 90th pct {np.percentile(ft[ft >= 0], 90):.0f}")
    later = du[(k > 0)]
    print(f"  later attempts: n {len(later)}, duration median {np.median(later) if len(later) else float('nan'):.0f}, IQR {np.percentile(later, [25, 75]) if len(later) else ''}; finished in them {fin[k > 0].mean() if (k > 0).any() else float('nan'):.2f}")
    tops = np.array([s["top"] for s in firsts])
    print("  first attempt, furthest phase reached: " + ", ".join(f"{NAMES[i]} {np.mean(tops == i):.2f}" for i in range(7) if np.mean(tops == i) > 0) + f"; with a drop {np.mean([s['drops'] > 0 for s in firsts]):.2f}")
    # funnel: P(reach phase >= X) for first attempts
    print("  first-attempt funnel P(reached >= phase): " + ", ".join(f"{NAMES[i]} {np.mean(tops >= i):.2f}" for i in range(1, 6)))
