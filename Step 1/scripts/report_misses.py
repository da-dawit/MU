"""Picking's misses by kind, from every-step logs (CW_STEP_LOG=2, cw_think_test5; OBS 5.266):

  python scripts/report_misses.py "results/box_f/cw5_slide/tests/think_picking_PSL_s*.json" [P0,P1,P3,P10]

Per protocol, over every life matched: the worlds ended at 0.9 or more (hit), and each miss by kind, in this order: it
rose and ended back on the floor (dropped while lifting, or while carrying, by the phase it fell in); it never rose
though its goal is in the air (never borne); held more than 1 cm below its goal (held low); more than 1 cm across from
it (held off across); turned more than 10 degrees from it, its top's symmetry counted (held turned); else near (other).
"""
import json, glob, sys, numpy as np
from collections import Counter
def wrap(a, per): return (a + per / 2) % per - per / 2
pat = sys.argv[1] if len(sys.argv) > 1 else "results/box_e/cw5_far_rich_all/tests/think_picking_PFX_s*.json"
prots = sys.argv[2].split(",") if len(sys.argv) > 2 else ["P0", "P1", "P3", "P4", "P5", "P7", "P10", "P2"]
D = [json.load(open(f)) for f in sorted(glob.glob(pat))]
print(f"{len(D)} lives from {pat}")
for p in prots:
    k = Counter(); n = 0
    for d in D:
        q = d[p]; st = np.asarray(q["steps"], float); last = np.asarray(q["last"], float); S = q["statics"]
        g = np.asarray(S["goal"], float); gy = np.asarray(S["goal_yaw"], float); sz = np.asarray(S["size"], float)
        for w in range(len(last)):
            n += 1
            if last[w] >= 0.9: k["hit"] += 1; continue
            ph = st[:, w, 0].astype(int); z = st[:, w, 4]; z0 = z[0]
            rose = np.flatnonzero(z > z0 + 0.01)
            fin = st[-1, w]; xy = np.linalg.norm(fin[2:4] - g[w, :2]); dz = fin[4] - g[w, 2]
            per = np.pi / 2 if abs(sz[w, 0] - sz[w, 1]) < 0.05 * max(sz[w, 0], sz[w, 1]) else np.pi
            dy = abs(np.degrees(wrap(fin[5] - gy[w], per)))
            if len(rose) and z[-1] < z0 + 0.005 and g[w, 2] > z0 + 0.01:      # it rose, and ended back on the floor
                t_fall = rose[-1]; phase_at = ph[max(t_fall - 1, 0)]
                k["dropped while lifting" if phase_at <= 2 else "dropped while carrying"] += 1
            elif not len(rose) and g[w, 2] > z0 + 0.015:
                k["never borne"] += 1
            elif dz < -0.01: k["held low (>1 cm)"] += 1
            elif xy > 0.01: k["held off across (>1 cm)"] += 1
            elif dy > 10: k["held turned (>10 deg)"] += 1
            else: k["near (other)"] += 1
    print(f"  {p:4s} n={n}: " + ", ".join(f"{a} {b}" for a, b in sorted(k.items(), key=lambda x: -x[1])))
