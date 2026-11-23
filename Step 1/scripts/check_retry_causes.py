"""Why retries fail (OBS 5.289; from saved step logs and the mind's own grip mapping, in seconds, nothing simulated):
  python scripts/check_retry_causes.py [results/box_f]
1. Knocked away: in every logged world (CW_STEP_LOG=2), how far the block travels across while the mind is in APPROACH,
   before any grip: on the first approach and on later ones; and whether it travels while a fingertip touches it.
2. Walled off: cw_think.map_grip on pick-and-place's real scene (choice_P0_s0.json), the block moved along the way to
   the goal and beyond the wall, for a felt two-finger grip: can the mind find any grip there?
"""
import glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import cw_think as TK                                       # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else "results/box_f"
print("1. The block's travel across (cm) during APPROACH, over the logged worlds")
first, later, n_w = [], [], 0
for f in sorted(glob.glob(os.path.join(root, "cw5_dx_*", "tests", "think_*_s0.json"))):
    for p, q in json.load(open(f)).items():
        if not (isinstance(q, dict) and "steps" in q) or len(np.asarray(q["steps"]).shape) != 3 or np.asarray(q["steps"]).shape[2] < 30:
            continue
        st = np.asarray(q["steps"], float)
        for w in range(st.shape[1]):
            ph = st[:, w, 0].astype(int); xy = st[:, w, 2:4]; n_w += 1
            step = np.linalg.norm(np.diff(xy, axis=0), axis=1); ap = ph[:-1] == TK.APPROACH
            starts = np.flatnonzero(ap & np.r_[True, ~ap[:-1]])
            for k, s0 in enumerate(starts):
                e = s0
                while e < len(ap) and ap[e]:
                    e += 1
                (first if k == 0 else later).append((float(step[s0:e].sum() * 100), e - s0, float(st[:, w, 1][-1])))
first, later = np.array(first), np.array(later).reshape(-1, 3)
print(f"   {n_w} worlds. First approaches: {len(first)}, travel {first[:, 0].mean():.2f} cm on average, moved over 2 cm in {np.mean(first[:, 0] > 2):.2f}")
if len(later):
    print(f"   Later approaches: {len(later)}, travel {later[:, 0].mean():.2f} cm on average, moved over 2 cm in {np.mean(later[:, 0] > 2):.2f}, over 5 cm in {np.mean(later[:, 0] > 5):.2f}; {later[:, 1].mean():.0f} steps each")

print("\n2. Can the mind map a grip when the block lies along the way to the goal? (the real scene, a felt two-finger grip)")
d = json.load(open(os.path.join(root, "cw5_grasp", "probe", "choice_P0_s0.json")))
sc = d["tasks"]["pick_and_place"]["worlds"][0]["scene"]; b0 = np.asarray(sc["movable"], np.float32)[0]
fix = np.asarray(sc["fixed"], np.float32); home = np.asarray(sc["home"], np.float32)
goal = np.asarray(d["tasks"]["pick_and_place"]["worlds"][0]["grips"][0]["subgoal"]["goal"], float)
print(f"   block at {np.round(b0[3:6] * 100, 1)} cm, goal {np.round(goal * 100, 1)}, the wall at {np.round(fix[0, 3:6] * 100, 1)} of size {np.round(fix[0, :3] * 100, 1)}; finger homes (xy cm) {np.round(home[:, :2] * 100, 0).tolist()}")
ep = TK.Episode(face=np.array([0, 2, -1]), lat=np.zeros(3), hfrac=np.full(3, 0.3), touching=np.array([True, True, False]),
                depth=0.01, rate=0.005, size=b0[:3].copy(), rise=0.1, held=60)
for x, y in [(0, -9), (0, -6), (0, 5.5), (0, 6.4), (0, 9), (3, 9), (-3.6, 4), (-9, 4.3), (-18.4, 4.2), (-14.7, -13.4)]:
    b = b0.copy(); b[3:5] = (x / 100, y / 100)
    face, cost = TK.map_grip(ep, b, home, fix[:, :10], walls=fix[:, :10])
    print(f"   block at ({x:6.1f}, {y:6.1f}) cm: {'a grip, faces ' + str(face.tolist()) if np.isfinite(cost) else 'NO GRIP: the mind has nothing to try'}")
