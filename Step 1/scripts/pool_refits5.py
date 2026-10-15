"""A committee of refits (OBS 5.148): several refits of the same life's act values, pooled into one emotion.

  PYTHONPATH=. /venv/main/bin/python scripts/pool_refits5.py --life results/cw_life5_g0 \\
      --refits results/cw_committee/r11,results/cw_committee/r12,... --out results/cw_life5_g0p --carry results/cw_life5_g0s

Every refit shares the life's feeling (GRU, z); only the act-value heads differ (refit_heads5). The committee keeps that
feeling and carries all their heads, so a choice is the mean over every refit's beliefs, not one refit's luck. Writes
<out>/mind4.pt (affect_heads = the total) with the life's world model, memory and record, and the arms that never read
the heads (fixed, always-deepest, rule) from --carry. Prints emotion's own choices by energy and presence.
"""
from __future__ import annotations

import argparse, os, shutil, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_mu4 as M4                                        # noqa: E402
from refit_heads5 import LIFE_FILES, load_lives, own_choices, table             # noqa: E402

CARRY = ("test5_pushing_fixed.json", "test5_pushing_fixeddeep.json", "test5_pushing_rule.json",
         "test5_picking_fixed.json", "test5_picking_rule.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--life", default="results/cw_life5_g0")
    ap.add_argument("--refits", required=True, help="comma-separated refit folders (refit_heads5 --out)")
    ap.add_argument("--out", default="results/cw_life5_g0p")
    ap.add_argument("--carry", default="results/cw_life5_g0s", help="where the head-free arms' tests are")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    dirs = [d for d in a.refits.split(",") if d]
    cks = [torch.load(os.path.join(d, "mind4.pt"), map_location=dev) for d in dirs]
    pooled = M4.pool_affects([M4.load_affect(ck, dev) for ck in cks])
    log(f"pooled {len(dirs)} refits: {pooled.heads} heads, context {pooled.nc}, exact call cost {pooled.eff_kc}")
    table(*own_choices(pooled, load_lives(os.path.join(a.life, "lives.npz")), dev), "the committee", log)
    os.makedirs(a.out, exist_ok=True)
    ck2 = dict(cks[0]); ck2["affect"] = pooled.state_dict(); ck2["affect_heads"] = pooled.heads
    ck2["committee"] = dict(refits=dirs, obs="5.148")
    torch.save(ck2, os.path.join(a.out, "mind4.pt"))
    for f in LIFE_FILES:
        if os.path.exists(os.path.join(a.life, f)):
            shutil.copy2(os.path.join(a.life, f), os.path.join(a.out, f))
    for f in CARRY:
        if os.path.exists(os.path.join(a.carry, f)):
            shutil.copy2(os.path.join(a.carry, f), os.path.join(a.out, f))
    log(f"saved {a.out}/mind4.pt")


if __name__ == "__main__":
    main()
