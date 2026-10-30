"""Checks MU_GRIP_REFLEX (OBS 5.244; cw_think: the body's grip reflexes), in seconds, without the simulator:
  python scripts/check_cw_reflex.py
a. holding is the task: off (no felt weight, no reflex) never; with the reflex, a block carried at its goal in the air
   within 2 cm; never a goal it is to let go, a block 2 cm or more off, or another phase; with the felt weight
   (hold_i > 0) as before;
b. the sinking reflex: no squeeze without a step before, nor for a fall under SINK; 1 mm (times the plasticity) for a
   fall over it; never beyond SQUEEZE_CAP;
c. off: the module's switch is off by default (the full pipeline, unchanged, is check_cw5_motor's and check_cw5_gut's).
"""
import importlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think(on):
    os.environ["MU_GRIP_REFLEX"] = "1" if on else "0"
    from step1.external import cw_think
    return importlib.reload(cw_think)


ok = True
TK = think(False)
H = TK.holding_is_the_task
a_ok = (not H(0.0, False, TK.CARRY, False, 0.01) and H(0.0, True, TK.CARRY, False, 0.01)
        and not H(0.0, True, TK.CARRY, True, 0.01) and not H(0.0, True, TK.CARRY, False, 0.025)
        and not H(0.0, True, TK.LIFT, False, 0.01) and H(0.3, False, TK.CARRY, False, 0.01))
print(f"a. holding is the task only for a block carried at its goal in the air (with the reflex or the felt weight): {a_ok}")
ok &= a_ok
S = TK.sink_squeeze
b_ok = (S(None, 0.0, 0.01) == (0.01, False) and S(0.0, -0.0003, 0.01) == (0.01, False)
        and abs(S(0.0, -0.001, 0.01)[0] - 0.011) < 1e-12 and S(0.0, -0.001, 0.01)[1]
        and abs(S(0.0, -0.001, 0.01, plast=2.0)[0] - 0.012) < 1e-12 and S(0.0, -0.002, 0.0248)[0] == TK.SQUEEZE_CAP)
print(f"b. the sinking reflex: none without a step before or under {TK.SINK * 1000:.1f} mm; 1 mm (x plasticity) over; "
      f"at most {TK.SQUEEZE_CAP * 1000:.0f} mm: {b_ok}"); ok &= b_ok
c_ok = TK.REFLEX is False and think(True).REFLEX is True and think(False).REFLEX is False
print(f"c. off by default, on with MU_GRIP_REFLEX=1: {c_ok}"); ok &= c_ok
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
