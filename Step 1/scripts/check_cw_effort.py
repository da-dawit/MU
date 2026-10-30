"""Checks MU_EFFORT (OBS 5.255; cw_think.imagined_score), in seconds, without the simulator:
  python scripts/check_cw_effort.py
a. off (the default): candidates are judged exactly as before (imagined distance, never lifted, gut);
b. on (MU_EFFORT=0.5): of two grips imagined to bring the block equally near, the gentler squeeze is chosen; a harder
   squeeze wins only if it is imagined to bring the block nearer by more than its effort (0.5 m per m: 5 mm per cm
   of squeeze).
"""
import importlib
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think(effort):
    os.environ["MU_EFFORT"] = str(effort)
    from step1.external import cw_think
    return importlib.reload(cw_think)


ok = True
TK = think(0)
d = torch.tensor([0.05, 0.05, 0.03]); lifted = torch.tensor([True, True, False]); gut = torch.tensor([0.5, 0.0, 1.0])
depth = torch.tensor([0.016, 0.022, 0.02])
old = d + 0.05 * (~lifted).float() - 0.02 * gut
a_ok = TK.EFFORT == 0 and torch.allclose(TK.imagined_score(d, lifted, gut, depth), old)
print(f"a. off by default: judged as before: {a_ok}"); ok &= a_ok
TK = think(0.5)
s = TK.imagined_score(torch.tensor([0.05, 0.05]), torch.tensor([True, True]), torch.zeros(2), torch.tensor([0.016, 0.022]))
s2 = TK.imagined_score(torch.tensor([0.05, 0.048]), torch.tensor([True, True]), torch.zeros(2), torch.tensor([0.016, 0.022]))
s3 = TK.imagined_score(torch.tensor([0.05, 0.040]), torch.tensor([True, True]), torch.zeros(2), torch.tensor([0.016, 0.022]))
b_ok = int(torch.argmin(s)) == 0 and int(torch.argmin(s2)) == 0 and int(torch.argmin(s3)) == 1
print(f"b. on: equal -> the gentler; 2 mm nearer for 6 mm more squeeze (3 mm of effort) -> still the gentler; 10 mm nearer -> the harder: {b_ok}")
ok &= b_ok
think(0)
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
