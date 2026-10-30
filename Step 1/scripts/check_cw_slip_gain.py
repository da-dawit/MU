"""Checks MU_SLIP_GAIN (OBS 5.261; cw_think.slip_step, used by the slip and the sinking reflexes), in seconds, without the
simulator:
  python scripts/check_cw_slip_gain.py
a. off (the default): a slip or a sinking block raises the squeeze by 1 mm (times the plasticity), as before;
b. on (MU_SLIP_GAIN=0.25): by a quarter of the squeeze when that is more than 1 mm, so a grip that starts at 0.33 cm
   reaches a working 1.5 cm in a few slips rather than a dozen; never beyond the cap.
"""
import importlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think(g):
    os.environ["MU_SLIP_GAIN"] = str(g)
    from step1.external import cw_think
    return importlib.reload(cw_think)


def slips_to(TK, start, target):
    d, n = start, 0
    while d < target and n < 100:
        d, _ = TK.sink_squeeze(0.0, -0.001, d); n += 1
    return n


ok = True
TK = think(0)
a_ok = (abs(TK.slip_step(0.02) - 0.001) < 1e-12 and abs(TK.slip_step(0.003, plast=2.0) - 0.002) < 1e-12
        and slips_to(TK, 0.0033, 0.015) == 12)
print(f"a. off by default: 1 mm a slip, as before (0.33 -> 1.5 cm in {slips_to(TK, 0.0033, 0.015)} slips): {a_ok}"); ok &= a_ok
TK = think(0.25)
n = slips_to(TK, 0.0033, 0.015)
b_ok = abs(TK.slip_step(0.002) - 0.001) < 1e-12 and abs(TK.slip_step(0.02) - 0.005) < 1e-12 and n <= 8 and \
    TK.sink_squeeze(0.0, -0.001, 0.024)[0] == TK.SQUEEZE_CAP
print(f"b. on: a quarter of the squeeze when more than 1 mm; 0.33 -> 1.5 cm in {n} slips; never past the cap: {b_ok}"); ok &= b_ok
think(0)
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
