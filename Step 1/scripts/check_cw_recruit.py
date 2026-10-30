"""Checks MU_GRIP_RECRUIT (OBS 5.253; cw_think.support_point and the recruiting in _feel/act), in seconds, without the
simulator:
  python scripts/check_cw_recruit.py
a. off (the default): the switch is off (the full pipeline, unchanged, is check_cw5_motor's and check_cw5_gut's);
b. the support point: a finger above and away from a held block first goes down beside it, on its own side (toward its
   home), below the block's bottom; once below the bottom (or under the block) it goes in under the bottom's middle, set
   a little into it, so it bears the weight and never pushes through a side;
c. on: the switch turns on with MU_GRIP_RECRUIT=1, after RECRUIT_AFTER sinks in one hold.
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think(on):
    os.environ["MU_GRIP_RECRUIT"] = "1" if on else "0"
    from step1.external import cw_think
    return importlib.reload(cw_think)


ok = True
TK = think(False)
a_ok = TK.RECRUIT is False
print(f"a. off by default: {a_ok}"); ok &= a_ok
blk = np.zeros(16); blk[0:3] = 0.065; blk[3:6] = [0.0, 0.0, 0.12]; blk[9] = 1.0          # a cube held 12 cm up
home = np.array([0.0, 0.2, 0.3])                                                         # the free finger's home: +y
bottom = 0.12 - 0.0325
far = TK.support_point(blk, np.array([0.0, 0.2, 0.2]), home)
low = TK.support_point(blk, np.array([0.0, 0.07, bottom - TK.TIP_R - 0.004]), home)
b_ok = (far[1] > 0.05 and abs(far[0]) < 1e-9 and far[2] < bottom - TK.TIP_R                     # beside it, on its side, below
        and np.allclose(low, [0.0, 0.0, bottom - TK.TIP_R + TK.SUPPORT_IN]))                    # then under it, set into it
print(f"b. down beside the block on its own side ({np.round(far, 3)}), then in under it ({np.round(low, 3)}): {b_ok}"); ok &= b_ok
c_ok = think(True).RECRUIT is True and TK.RECRUIT_AFTER == 3 and think(False).RECRUIT is False
print(f"c. on with MU_GRIP_RECRUIT=1, after {TK.RECRUIT_AFTER} sinks in one hold: {c_ok}"); ok &= c_ok
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
