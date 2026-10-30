"""Checks MU_CAUTION (OBS 5.262; cw_think.caution_risk, used where imagination weighs the members' disagreement), in
seconds, without the simulator:
  python scripts/check_cw_caution.py
a. off (the default): no weight on the members' disagreement unless the mind brings its own (as before);
b. on (MU_CAUTION=1): a constant caution over every candidate, so a grip the members disagree on by 1 cm counts as 1 cm
   further from its goal; a mind's own risk act is kept as it is.
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think(c):
    os.environ["MU_CAUTION"] = str(c)
    from step1.external import cw_think
    return importlib.reload(cw_think)


ok = True
TK = think(0)
own = np.array([0.3, -0.2])
a_ok = TK.caution_risk(None, 4) is None and TK.caution_risk(own, 2) is own
print(f"a. off by default: no caution unless the mind has its own: {a_ok}"); ok &= a_ok
TK = think(1.0)
r = TK.caution_risk(None, 3)
b_ok = r is not None and np.allclose(r, 1.0) and len(r) == 3 and TK.caution_risk(own, 2) is own
print(f"b. on: caution 1.0 over every candidate ({r}); a mind's own risk kept: {b_ok}"); ok &= b_ok
think(0)
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
