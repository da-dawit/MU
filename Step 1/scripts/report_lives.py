"""Why lives differ (OBS 5.250): models swapped between lives, and the grips each life chooses.

  python scripts/report_lives.py [results/box_e] [--own results/box_d/cw5_ease/tests:PE]

1. **The swap**, per task and life, paired by world with the life's own test (P_ease, OBS 5.246): lives 2-4 with life 0's
   world and hand models (cw5_swap0, PSW0), lives 0-1 with life 2's (cw5_swap2, PSW2). The decision rule (OBS 5.250):
   lives 2-4 gaining at least +0.10 on picking with life 0's models, and lives 0-1 losing with life 2's, puts the cause in
   the world model.
2. **The grips** (picking, every step logged with the chosen grip, cw5_grip_rich, PGX): per life, over the plans held
   while carrying, the fingers used, the faces (an opposite pair or not), the place across a face and the height on it,
   the squeeze; and how each relates to the episode's final success.
"""
import glob, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_cw5_gut import load, boot                       # noqa: E402

COLS = ("phase", "success", "x", "y", "z", "yaw", "t0x", "t0y", "t0z", "t1x", "t1y", "t1z", "t2x", "t2y", "t2z",
        "plan_gx", "plan_gy", "plan_gz", "release", "depth", "stall", "frustration",
        "face0", "face1", "face2", "lat0", "lat1", "lat2", "hfrac0", "hfrac1", "hfrac2", "use0", "use1", "use2")
I = {k: i for i, k in enumerate(COLS)}
CARRY = 3


def paired(own, other, lives):
    units = {}
    for l in lives:
        if l not in own or l not in other:
            continue
        for p in set(own[l]) & set(other[l]):
            x, y = np.asarray(own[l][p]["last"], float), np.asarray(other[l][p]["last"], float); n = min(len(x), len(y))
            units[l, p] = y[:n] - x[:n]
    return units


def swap(D, own_d, own_tag):
    print("1. The swap (development worlds; B - A paired by world: the life with another life's models, against its own)")
    for task in ("picking", "pushing"):
        own = load(own_d, task, own_tag)
        for tag, sub, lives, whose in (("PSW0", "cw5_swap0", (2, 3, 4), "life 0's"), ("PSW2", "cw5_swap2", (0, 1), "life 2's")):
            other = load(os.path.join(D, sub, "tests"), task, tag)
            if not other:
                print(f"   {task}, {tag}: (no tests)"); continue
            units = paired(own, other, lives)
            if not units:
                continue
            m, lo, hi = boot(units)
            per = {l: (np.mean([np.mean(v["last"]) for v in own[l].values()]), np.mean([np.mean(v["last"]) for v in other[l].values()]))
                   for l in lives if l in own and l in other}
            print(f"   {task}: lives {','.join(map(str, lives))} with {whose} models {m:+.3f} [{lo:+.3f}, {hi:+.3f}]; per life "
                  + "  ".join(f"s{l} {a:.3f} -> {b:.3f}" for l, (a, b) in sorted(per.items())))


def grips(D):
    print("\n2. The grips chosen (picking; plans held while carrying, every step; per life)")
    files = sorted(glob.glob(os.path.join(D, "cw5_grip_rich", "tests", "think_picking_PGX_s*.json")))
    if not files:
        print("   (no grip logs)"); return
    print("   life | final | fingers 2/3 | opposite pair | |place across| | height on face | squeeze cm | final by fingers 2 / 3")
    for f in files:
        l = int(re.search(r"_s(\d+)\.json$", f).group(1)); r = json.load(open(f))
        nf, opp, lat, hf, dep, fin = [], [], [], [], [], []
        for p, v in r.items():
            if not isinstance(v, dict) or "steps" not in v:
                continue
            st = np.asarray(v["steps"], float)
            if st.shape[-1] < len(COLS):
                continue
            for w in range(st.shape[1]):
                ca = st[:, w, I["phase"]] == CARRY
                if ca.sum() < 10:
                    continue
                row = st[ca, w].mean(0); use = st[ca, w, I["use0"]:I["use2"] + 1].mean(0) > 0.5
                face = np.round(st[ca, w, I["face0"]:I["face2"] + 1].mean(0)).astype(int)
                fs = [face[i] for i in range(3) if use[i] and face[i] >= 0]
                nf.append(int(use.sum())); opp.append(any((a - b) % 4 == 2 for i, a in enumerate(fs) for b in fs[i + 1:]))
                lat.append(float(np.mean(np.abs(row[I["lat0"]:I["lat2"] + 1][use]))) if use.any() else np.nan)
                hf.append(float(np.mean(row[I["hfrac0"]:I["hfrac2"] + 1][use]))) if use.any() else np.nan
                dep.append(row[I["depth"]]); fin.append(st[-1, w, I["success"]])
        nf, opp, fin = np.array(nf), np.array(opp), np.array(fin)
        f2 = fin[nf == 2].mean() if (nf == 2).any() else float("nan"); f3 = fin[nf == 3].mean() if (nf == 3).any() else float("nan")
        print(f"   s{l}   | {fin.mean():.2f}  | {np.mean(nf == 2):.0%}/{np.mean(nf == 3):.0%}     | {opp.mean():.0%}          | "
              f"{np.nanmedian(lat):.2f}          | {np.nanmedian(hf):+.2f}         | {100 * np.median(dep):.2f}       | {f2:.2f} / {f3:.2f}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    D = args[0] if args else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "box_e")
    own = "results/box_d/cw5_ease/tests:PE"
    for i, a in enumerate(sys.argv):
        if a == "--own" and i + 1 < len(sys.argv):
            own = sys.argv[i + 1]
    od, ot = own.rsplit(":", 1)
    swap(D, od, ot)
    grips(D)


if __name__ == "__main__":
    main()
