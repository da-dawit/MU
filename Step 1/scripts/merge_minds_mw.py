"""One mind from lives lived in parallel (collect_mw.py groups): their stories and felt instances together.
  PYTHONPATH=. python scripts/merge_minds_mw.py --out results/mw_final/data/mind_dev.pkl results/mw_final/data/mind_g0.pkl ...
"""
from __future__ import annotations

import argparse, os, pickle, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import mw_mind as MM                                         # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("parts", nargs="+")
a = ap.parse_args()
parts = [pickle.load(open(p, "rb")) for p in a.parts]
mem, gut = MM.merge(parts)
with open(a.out, "wb") as f:
    pickle.dump((mem, gut, None), f)
print(f"merged {len(parts)} lives: {len(mem)} stories, {len(gut)} felt instances -> {a.out}")
