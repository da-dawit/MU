"""Checks MU_GRIP_EASE (OBS 5.246; cw_think: loosen to move), in seconds, without the simulator:
  python scripts/check_cw_ease.py
a. the rule: no easing without a stall, nor between every EASE_EVERY stalled steps; 1 mm (times the plasticity) at
   each EASE_EVERY-th; never below EASE_FLOOR, and nothing at the floor;
b. with the sinking reflex: eased below what holds, a sinking block is squeezed back up, so the grip settles near the
   lightest that holds (a stalled carry eased from 2.5 cm, sinking below 1.5 cm, ends between 1.4 and 1.6 cm);
c. off: the module's switch is off by default (the full pipeline, unchanged, is check_cw5_motor's and check_cw5_gut's).
"""
import importlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think(on):
    os.environ["MU_GRIP_EASE"] = "1" if on else "0"
    from step1.external import cw_think
    return importlib.reload(cw_think)


ok = True
TK = think(False)
E = TK.ease_squeeze; N = TK.EASE_EVERY
a_ok = (E(0, 0.02) == (0.02, False) and E(N - 1, 0.02) == (0.02, False) and abs(E(N, 0.02)[0] - 0.019) < 1e-12
        and E(N, 0.02)[1] and abs(E(2 * N, 0.02, plast=2.0)[0] - 0.018) < 1e-12 and E(N, 0.0105)[0] == TK.EASE_FLOOR
        and E(N, TK.EASE_FLOOR) == (TK.EASE_FLOOR, False))
print(f"a. eases 1 mm (x plasticity) every {N} stalled steps, never below {TK.EASE_FLOOR * 100:.0f} cm: {a_ok}"); ok &= a_ok
depth, prev, stall, z = 0.025, None, 0, 0.0          # a stalled carry: the block sinks whenever held lighter than 1.5 cm
for t in range(400):
    stall += 1
    depth, _ = E(stall, depth)
    rel = z - (0.001 if depth < 0.015 else 0.0)      # its height in the grip falls 1 mm a step below what holds
    depth, sank = TK.sink_squeeze(prev, rel, depth)
    prev, z = rel, rel
b_ok = 0.014 <= depth <= 0.016
print(f"b. with the sinking reflex the eased grip settles at {depth * 100:.2f} cm, near the lightest that holds: {b_ok}")
ok &= b_ok
c_ok = TK.EASE is False and think(True).EASE is True and think(False).EASE is False
print(f"c. off by default, on with MU_GRIP_EASE=1: {c_ok}"); ok &= c_ok
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
