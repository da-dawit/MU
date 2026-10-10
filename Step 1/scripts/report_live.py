"""Verdicts L1-L3 for living MU (OBS 5.97 / 5.111), with paired bootstrap intervals over robots x episodes.

  python scripts/report_live.py [--dir results/box_cw/cw_live_life]

Every arm lived the same worlds (episode e, robot j), so differences are paired.
"""
from __future__ import annotations

import argparse, glob, json, os
import numpy as np


def boot(d, n=4000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/box_cw/cw_live_life")
    ap.add_argument("--fig", default="", help="also draw the life episode by episode (png)")
    a = ap.parse_args()
    res = {}
    for f in sorted(glob.glob(os.path.join(a.dir, "live_*.json"))):
        res.update(json.load(open(f)))
    for arm, r in res.items():
        print(f"{arm:8s} episodes: " + " ".join(f"{x:.2f}" for x in r["life"]) +
              f" | life mean {r['life_mean']:.3f} | space A after {r['space A after']:.3f}")
    if not all(k in res for k in ("static", "uniform", "emotion")):
        print("waiting for all three arms"); return
    life = {k: np.asarray(res[k]["per_robot"]).ravel() for k in res}
    home = {k: np.asarray(res[k]["space A after per_robot"]) for k in res}
    d1 = boot(life["emotion"] - life["static"]); d2 = boot(life["emotion"] - life["uniform"])
    d3u = boot(home["emotion"] - home["uniform"]); d3s = boot(home["emotion"] - home["static"])
    print(f"L1 emotion - static, life-long: {d1[0]:+.3f} [{d1[1]:+.3f}, {d1[2]:+.3f}]  => {'PASS' if d1[0] > 0 else 'FAIL'}")
    print(f"L2 emotion - uniform, life-long: {d2[0]:+.3f} [{d2[1]:+.3f}, {d2[2]:+.3f}]  => {'PASS' if d2[0] >= 0 else 'FAIL'}")
    ok3 = d3u[0] >= 0 and d3s[0] >= -0.05
    print(f"L3 back in space A: emotion - uniform {d3u[0]:+.3f} [{d3u[1]:+.3f}, {d3u[2]:+.3f}], emotion - static "
          f"{d3s[0]:+.3f} [{d3s[1]:+.3f}, {d3s[2]:+.3f}]  => {'PASS' if ok3 else 'FAIL'}")
    half = len(res["static"]["life"]) // 2                   # learning within the life: late episodes vs early ones
    for k in ("static", "uniform", "emotion"):
        L = np.asarray(res[k]["per_robot"])
        print(f"{k:8s} late half - early half: {L[half:].mean() - L[:half].mean():+.3f}")
    if a.fig:
        figure(res, a.fig)


def figure(res, path):
    """The life in never-seen space B, episode by episode: mean last fractional success with a 95% interval per arm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid, surf = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
    col = {"emotion": "#2a78d6", "uniform": "#eb6834", "static": "#52514e"}
    lab = {"emotion": "emotion: learns most from what surprised it", "uniform": "learns from every experience alike",
           "static": "no learning while living"}
    fig, ax = plt.subplots(figsize=(6.4, 3.6), facecolor=surf); ax.set_facecolor(surf)
    for k in ("static", "uniform", "emotion"):
        L = np.asarray(res[k]["per_robot"]); x = np.arange(1, len(L) + 1)
        st = [boot(r) for r in L]
        ax.fill_between(x, [s[1] for s in st], [s[2] for s in st], color=col[k], alpha=0.12, linewidth=0)
        ax.plot(x, [s[0] for s in st], color=col[k], linewidth=2, marker="o", markersize=4, label=lab[k])
    ax.set_xlabel("episode in never-seen worlds (P11: everything from space B)", color=ink)
    ax.set_ylabel("fractional success (last step)", color=ink)
    ax.set_title("Living MU: learning while acting in worlds it never saw", loc="left", fontsize=10, color=ink)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(True, color=grid, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(colors=ink2)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    print("figure", path)


if __name__ == "__main__":
    main()
