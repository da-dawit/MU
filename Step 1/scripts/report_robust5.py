"""How far a refit moves the grown mind's behaviour at test, with and without bootstrapped heads (OBS 5.142).

  python scripts/report_robust5.py [--dir results/box_cw/cw_robust5] [--ref results/box_cw/cw_life5_g0s]

Reads each refit's 16-robot check (b<boot>_s<seed>/diag_test5_pushing.json, written by run_queue_cw5_robust.sh) and
prints, per refit and protocol: last fractional success, deep thinking, hold, calls, the calls' energy, end energy and
deaths; then, per variant, the spread of each over the seeds. A smaller spread means a policy the data decides rather
than the fit.
"""
from __future__ import annotations

import argparse, glob, json, os
import numpy as np

KEYS = ("last", "deep", "light", "hold", "call", "calls_e", "energy", "deaths", "think")


def row(r):
    return dict(last=r["last"], deep=r["acts"]["think"][2], light=r["acts"]["think"][0], hold=r["acts"]["commit"][1],
                call=r["acts"]["social"][1], calls_e=r["budget"]["calls"], energy=r["energy"], deaths=r["deaths"],
                think=r["think"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/box_cw/cw_robust5")
    ap.add_argument("--ref", default="results/box_cw/cw_life5_g0s", help="the refit S2 tests (seed 5142, no bootstrap)")
    a = ap.parse_args()
    runs = {}
    for f in sorted(glob.glob(os.path.join(a.dir, "*_s*", "diag_test5_pushing.json"))):
        name = os.path.basename(os.path.dirname(f))
        runs[name] = json.load(open(f)).get("emotion", {})
    ref = os.path.join(a.ref, "diag_test5_pushing.json")
    if os.path.exists(ref):
        runs["b0_s5142 (S2's)"] = json.load(open(ref)).get("emotion", {})
    if not runs:
        print(f"no refit checks in {a.dir} yet"); return
    print("refit            proto  last   deep  light  hold   call  calls_e energy deaths think")
    for name, res in runs.items():
        for p in sorted(res, key=lambda s: int(s[1:])):
            v = row(res[p])
            print(f"{name:16s} {p:5s} " + " ".join(f"{v[k]:6.3f}" if k not in ("deaths",) else f"{v[k]:5d} " for k in
                                                   ("last", "deep", "light", "hold", "call", "calls_e", "energy",
                                                    "deaths", "think")))
    print("\nspread over seeds (std; mean in brackets), per variant and protocol:")
    names = {"b0": "refit", "b1": "bootstrapped", "x_social": "exact call cost, call heads", "x_all": "exact call cost, all heads"}
    for b in sorted({n.split(" ")[0].rsplit("_s", 1)[0] for n in runs}):
        group = {n: r for n, r in runs.items() if n.split(" ")[0].rsplit("_s", 1)[0] == b}
        if len(group) < 2:
            continue
        for p in ("P0", "P8"):
            vals = [row(r[p]) for r in group.values() if p in r]
            if len(vals) < 2:
                continue
            print(f"  {names.get(b, b)} {p} (n {len(vals)}): " + ", ".join(
                f"{k} {np.std([v[k] for v in vals]):.3f} [{np.mean([v[k] for v in vals]):.3f}]"
                for k in ("last", "deep", "hold", "call", "energy", "think")))


if __name__ == "__main__":
    main()
