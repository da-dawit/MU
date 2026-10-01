"""Per-seed statistics for the parallel emotion-memory batch (math/14 §5): paired effects across probe conditions within
each seed (n = 4 seeds), mean ± sd and the paired t. Usage: python scripts/stats_pem.py results/pem_remote/pem/runs"""
import json, sys
from pathlib import Path
import numpy as np


def seeds(root, arm):
    out = {}
    for f in sorted((Path(root) / arm).glob("vanilla_seed*_probes.json")):
        out[int(f.name.split("seed")[1].split("_")[0])] = json.load(open(f))
    return out


def summ(x, label, unit=""):
    x = np.asarray([v for v in x if np.isfinite(v)])
    if len(x) < 2:
        print(f"  {label:66s} n={len(x)}"); return
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if x.std(ddof=1) > 0 else float("inf")
    print(f"  {label:66s} {x.mean():+.3f} ± {x.std(ddof=1):.3f}{unit}  t({len(x) - 1}) = {t:+.1f}  seeds {np.round(x, 3).tolist()}")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/pem_remote/pem/runs"
    B = lambda p, c, k: p["BURN"][c].get(k, np.nan)
    fd = lambda p, c: B(p, c, "food_hungry") - B(p, c, "food_sated")
    rd = lambda p, c: B(p, c, "rest_injured") - B(p, c, "rest_healthy")
    for world in ("stable", "flip"):
        print(f"\n===== {world} world =====")
        for arm in ("plain", "plaingut", "parallel", "parallel_fixedq", "serial"):
            S = seeds(root, f"pem_{arm}_{world}")
            if not S:
                continue
            P = list(S.values())
            print(f"{arm}:")
            summ([B(p, "tables_frozen", "contacts_after_first_per_env") - B(p, "live", "contacts_after_first_per_env") for p in P],
                 "P2 one burn: repeats(memory frozen) - repeats(live)")
            if arm in ("parallel", "parallel_fixedq", "serial"):
                live = np.array([B(p, "live", "contacts_after_first_per_env") for p in P])
                frz = np.array([B(p, "tables_frozen", "contacts_after_first_per_env") for p in P])
                zl = np.array([B(p, "zlesion", "contacts_after_first_per_env") for p in P])
                summ((frz - zl) / np.maximum(frz - live, 1e-9), "P3 knowledge kept with z off: (frozen - zoff)/(frozen - live)")
                summ([fd(p, "live") - fd(p, "zlesion") for p in P], "P3 hunger-dependent food approach lost with z off: live - zoff")
                summ([rd(p, "live") - rd(p, "zlesion") for p in P], "P3 injury-dependent resting lost with z off: live - zoff")
                summ([fd(p, "tables_frozen") - fd(p, "live") for p in P], "P3 food dependence with memory frozen: frozen - live (keep >= 0)")
                summ([rd(p, "tables_frozen") - rd(p, "live") for p in P], "P3 resting dependence with memory frozen: frozen - live")
            if world == "flip" and all("ADAPT" in p for p in P):
                A = [p["ADAPT"] for p in P]
                summ([a["live"]["L_late"] - a["live_emoff"]["L_late"] for a in A], "P4 recovery: link on - link cut at test")
                summ([a["live"]["haz_step_late"] - a["live_emoff"]["haz_step_late"] for a in A], "P4 stepping onto now-feeding hazards: on - cut")
                summ([a["live"]["L_late"] - a["frozen"]["L_late"] for a in A], "P4 recovery: memory live - memory frozen")
                summ([a["live"]["L_late"] - a["live_zlesion"]["L_late"] for a in A], "P4 recovery: z on - z off")
                summ([a["poison_live"]["haz_step_late"] - a["poison_live_emoff"]["haz_step_late"] for a in A],
                     "P4b after poison: hazard steps, link on - cut (doubt spreads)")
                summ([a["live"]["L_late"] - a["sham_live"]["L_late"] for a in A], "recovery vs sham (live)")


if __name__ == "__main__":
    main()
