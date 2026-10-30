"""Checks MU_LEND_FLOOR (OBS 5.252; mu_mind.lend_depth, used by mu_mind's and cw_gut's recall), in seconds, without the
simulator:
  python scripts/check_cw_lend.py
a. off (the default, MU_LEND_FLOOR=1): a squeeze lent by the stories raises this world's floor, never lowers it (as before);
b. on (MU_LEND_FLOOR=0): a lent squeeze leaves the floor alone, whether there is one (from a slip) or not;
c. what is felt now still sets the floor: the slip and sinking reflexes (check_cw_reflex) and coping are untouched.
"""
import importlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def mind(floor):
    os.environ["MU_LEND_FLOOR"] = "1" if floor else "0"
    from step1.external import mu_mind
    return importlib.reload(mu_mind)


ok = True
MM = mind(True)
f = {}; MM.lend_depth(f, (0, 1), 0.022); g = {(0, 1): 0.025}; MM.lend_depth(g, (0, 1), 0.02)
a_ok = MM.LEND_FLOOR and f == {(0, 1): 0.022} and g == {(0, 1): 0.025}
print(f"a. off by default: a lent squeeze raises the floor ({f}) and never lowers it ({g}): {a_ok}"); ok &= a_ok
MM = mind(False)
f = {}; MM.lend_depth(f, (0, 1), 0.022); g = {(0, 1): 0.018}; MM.lend_depth(g, (0, 1), 0.024)
b_ok = (not MM.LEND_FLOOR) and f == {} and g == {(0, 1): 0.018}
print(f"b. on: a lent squeeze leaves the floor alone ({f}, {g}): {b_ok}"); ok &= b_ok
from step1.external import cw_think as TK
TK = importlib.reload(TK)
d, sank = TK.sink_squeeze(0.0, -0.001, 0.015)
c_ok = sank and abs(d - 0.016) < 1e-12
print(f"c. what is felt now still squeezes harder (a sinking block: 1.5 -> {d * 100:.1f} cm): {c_ok}"); ok &= c_ok
mind(True)
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
