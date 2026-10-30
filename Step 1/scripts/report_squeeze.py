"""How the squeeze shapes a carry (OBS 5.246), from rich step logs (CW_STEP_LOG=2, cw_think_test5):

  python scripts/report_squeeze.py results/box_d/cw5_pick_rich/tests:PRX results/box_d/cw5_ease_rich/tests:PEX [...]

Per log (directory:tag, all its lives), over the worlds with a carry (20 steps or more): the share whose carry stalled
far from the goal (40 steps or more, 3 cm or more away), the squeeze while carrying, how fast the carry closed the gap
while far (mm a step), and the final success; by squeeze depth, and per protocol. The reflexes' events (ease, sink,
slip) are counted from the tests' own records.
"""
import glob, json, os, re, sys
import numpy as np

COLS = ("phase", "success", "x", "y", "z", "yaw", "t0x", "t0y", "t0z", "t1x", "t1y", "t1z", "t2x", "t2y", "t2z",
        "plan_gx", "plan_gy", "plan_gz", "release", "depth", "stall", "frustration")
I = {k: i for i, k in enumerate(COLS)}
CARRY = 3


def carries(d, tag):
    rows, ev = [], {}
    for f in sorted(glob.glob(os.path.join(d, f"think_*_{tag}_s*.json"))):
        if not re.search(rf"_{tag}_s\d+\.json$", f):
            continue
        r = json.load(open(f))
        for p, v in r.items():
            if not isinstance(v, dict) or "statics" not in v:
                continue
            for e, c in (v.get("events") or {}).items():
                ev[e] = ev.get(e, 0) + c
            st = np.asarray(v["steps"], float); g = np.asarray(v["statics"]["goal"], float)
            for w in range(st.shape[1]):
                ca = st[:, w, I["phase"]] == CARRY
                if ca.sum() < 20:
                    continue
                gap = np.linalg.norm(st[:, w, I["x"]:I["z"] + 1] - g[w], axis=1)
                far = ca & (gap > 0.03); k = np.where(far)[0]
                speed = (gap[k[0]] - gap[k[-1]]) / len(k) * 1000 if len(k) > 5 else np.nan
                rows.append(dict(p=p, depth=float(st[ca, w, I["depth"]].mean()), stalled=bool(far.sum() >= 40),
                                 last=float(st[-1, w, I["success"]]), speed=speed))
    return rows, ev


def main():
    for arg in sys.argv[1:]:
        d, tag = arg.rsplit(":", 1)
        rows, ev = carries(d, tag)
        if not rows:
            print(f"== {tag}: no rich steps in {d}"); continue
        A = lambda k: np.array([r[k] for r in rows], float)
        print(f"== {tag} ({d}): {len(rows)} carries; stalled far {A('stalled').mean():.0%}; squeeze while carrying "
              f"{100 * np.median(A('depth')):.2f} cm (median); carry speed {np.nanmedian(A('speed')):.2f} mm/step; final "
              f"success {A('last').mean():.3f}; events " + ", ".join(f"{e} {ev[e]}" for e in ("ease", "sink", "slip", "drop", "stuck") if e in ev))
        for lo, hi in ((0, 0.012), (0.012, 0.016), (0.016, 0.02), (0.02, 0.024), (0.024, 0.031)):
            m = (A("depth") >= lo) & (A("depth") < hi)
            if m.sum():
                print(f"   squeeze [{100 * lo:.1f}, {100 * hi:.1f}) cm: {m.sum():3d} carries, stalled {A('stalled')[m].mean():.0%}, "
                      f"final {A('last')[m].mean():.2f}")
        ps = sorted({r["p"] for r in rows}, key=lambda p: int(p[1:]))
        print("   per protocol (stalled / final): " + "  ".join(
            f"{p} {np.mean([r['stalled'] for r in rows if r['p'] == p]):.0%}/{np.mean([r['last'] for r in rows if r['p'] == p]):.2f}" for p in ps))


if __name__ == "__main__":
    main()
