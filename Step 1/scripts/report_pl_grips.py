"""Why practice cost the learned-grip children's pushing (OBS 5.267's addendum), from logged replays of both paired
tests (results/box_f/cw5_pl_rich: PLFX without practice, PLPX with it; lives 2 and 3, all 12 protocols in order, so the
replays match PL_far and PL_practised exactly):

  python scripts/report_pl_grips.py

Per life: the worlds the practised memory lost (by 0.05 or more) against those it kept, and the first grip each chose
(fingers used, an opposite pair or not, squeeze, height on the face) and the attempts made."""
import json, numpy as np
D = "results/box_f/cw5_pl_rich/tests"
def first_grip(st, w):
    ph = st[:, w, 0].astype(int); t = np.flatnonzero(ph >= 1)
    if not len(t): return None
    t = t[0]; use = st[t, w, 31:34] > 0.5; f = st[t, w, 22:25].astype(int)
    opp = any(((f[i] - f[j]) % 4) == 2 for i in range(3) for j in range(3) if use[i] and use[j] and i < j)
    return dict(n=int(use.sum()), opp=opp, depth=float(st[t, w, 19]), hf=float(np.mean(st[t, w, 28:31][use])) if use.any() else np.nan,
                attempts=None)
for s in (2, 3):
    a = json.load(open(f"{D}/think_pushing_PLFX_s{s}.json")); b = json.load(open(f"{D}/think_pushing_PLPX_s{s}.json"))
    fb = json.load(open(f"results/box_f/cw5_pl_far_b/tests/think_pushing_PLFB_s{s}.json")); pb = json.load(open(f"results/box_f/cw5_pl_practised/tests/think_pushing_PLPR_s{s}.json"))
    same = sum(np.allclose(a[p]["last"], fb[p]["last"]) and np.allclose(b[p]["last"], pb[p]["last"]) for p in a if p.startswith("P"))
    print(f"life {s}: the logged replay matches both paired tests on {same} of 12 protocols")
    lost, kept = [], []
    for p in [f"P{i}" for i in range(12)]:
        la, lb = np.asarray(a[p]["last"], float), np.asarray(b[p]["last"], float)
        sa, sb = np.asarray(a[p]["steps"], float), np.asarray(b[p]["steps"], float)
        for w in range(len(la)):
            ga, gb = first_grip(sa, w), first_grip(sb, w)
            if ga is None or gb is None: continue
            (lost if lb[w] < la[w] - 0.05 else kept).append((ga, gb, a[p]["attempts"][w], b[p]["attempts"][w]))
    for name, rows in (("lost", lost), ("kept", kept)):
        if not rows: continue
        f = lambda k, i: np.mean([r[i][k] for r in rows])
        print(f"   {name:4s} n={len(rows):3d}: fingers {f('n',0):.2f} -> {f('n',1):.2f}; opposite pair {f('opp',0):.2f} -> {f('opp',1):.2f}; "
              f"squeeze {100*f('depth',0):.2f} -> {100*f('depth',1):.2f} cm; height {f('hf',0):+.2f} -> {f('hf',1):+.2f}; "
              f"attempts {np.mean([r[2] for r in rows]):.2f} -> {np.mean([r[3] for r in rows]):.2f}")
