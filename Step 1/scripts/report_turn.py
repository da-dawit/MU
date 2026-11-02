"""Can MU's fingers turn a block? (OBS 5.266's addendum; MU_TURN=2, every step logged: results/box_f/cw5_turndiag)

  python scripts/report_turn.py [results/box_f/cw5_turndiag/tests] [TDX_s0]

Per world of P10, over the carry's first 20 steps: the turn needed (the goal's yaw against the block's, its top's
symmetry counted), the block's turn, and the gripping fingertips' turn round the block's centre; the squeeze, and the
block's error from the goal's yaw at the end. Over the worlds needing more than 5 degrees: the share of the need made
(median), and how often the right way.
"""
import json, os, sys, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "results/box_f/cw5_turndiag/tests"
TAG = sys.argv[2] if len(sys.argv) > 2 else "TDX_s0"
def wrap(a, per): return (a + per / 2) % per - per / 2
for task in ("picking", "pushing"):
    q = json.load(open(os.path.join(D, f"think_{task}_{TAG}.json")))["P10"]
    st = np.asarray(q["steps"], float); S = q["statics"]; gy = np.asarray(S["goal_yaw"], float); sz = np.asarray(S["size"], float)
    last = np.asarray(q["last"], float)
    print(f"\n{task} P10 (MU_TURN=2): mean last {last.mean():.3f}, full success {np.mean(last >= 0.9):.2f}")
    print("   world | needed (deg) | block turned in carry | tips turned round centre | carry steps | squeeze cm | end err (deg) | last")
    need_all, got_all = [], []
    for w in range(st.shape[1]):
        ph = st[:, w, 0].astype(int); yaw = st[:, w, 5]; c = st[:, w, 2:4]; use = st[:, w, 31:34] > 0.5
        per = np.pi / 2 if abs(sz[w, 0] - sz[w, 1]) < 0.05 * max(sz[w, 0], sz[w, 1]) else np.pi
        ca = np.flatnonzero(ph == 3)
        if len(ca) < 3:
            print(f"   {w:5d} | (no carry)"); continue
        t0, t1 = ca[0], min(ca[0] + 20, ca[-1])
        need = wrap(gy[w] - yaw[t0], per); got = wrap(yaw[t1] - yaw[t0], per)
        tips = st[:, w, 6:15].reshape(-1, 3, 3)[:, :, 0:2]
        ang = lambda t: np.array([np.arctan2(*(tips[t, f] - c[t])[::-1]) for f in range(3)])
        u = use[t0]
        tip_turn = np.degrees(np.mean(wrap(ang(t1)[u] - ang(t0)[u], 2 * np.pi))) if u.any() else np.nan
        end = wrap(gy[w] - yaw[-1], per)
        need_all.append(need); got_all.append(got)
        print(f"   {w:5d} | {np.degrees(need):+7.1f} | {np.degrees(got):+7.1f} | {tip_turn:+7.1f} | {len(ca):4d} | {100 * st[t0, w, 19]:.1f} | {np.degrees(end):+6.1f} | {last[w]:.2f}")
    n, g = np.degrees(np.array(need_all)), np.degrees(np.array(got_all))
    m = np.abs(n) > 5
    if m.any():
        print(f"   where a turn of more than 5 deg was needed (n={m.sum()}): block turned {np.median(g[m] / n[m]) * 100:.0f}% of it (median), "
              f"in the right direction in {np.mean(np.sign(g[m]) == np.sign(n[m])):.2f}")
