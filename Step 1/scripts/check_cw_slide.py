"""Checks MU_GRIP_SLIDE (OBS 5.266; cw_think.slide_squeeze, ease_squeeze's floor), in seconds, without the simulator:
  python scripts/check_cw_slide.py
a. off (the default): the switch is off, and the ease without a floor eases exactly as before;
b. the rule: no anchor, or a fall of SLIDE_TOL or less below the grip's highest, changes nothing; more than SLIDE_TOL
   squeezes 1 mm harder (times the plasticity) than the harder of now and the grip that last held it still, never
   above SQUEEZE_CAP; the ease never goes below the floor it is given;
c. a slow slide (0.15 mm a step whenever held lighter than 1.5 cm: too slow for the sinking reflex's 0.5 mm a step),
   in a stalled carry eased from 2.5 cm: off, the grip eases to 1 cm and the block slides out of it (as OBS 5.266's
   drops); on, the ease stops once it slides, each slide of SLIDE_TOL squeezes it back to the grip that last held it
   still and 1 mm more, and it ends held at what holds (1.5 cm), not eased below it again, having slid under 1 cm.
"""
import importlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think(on):
    os.environ["MU_GRIP_SLIDE"] = "1" if on else "0"
    from step1.external import cw_think
    return importlib.reload(cw_think)


def carry(TK, on, steps=400, holds=0.015, rate=0.00015):
    """A stalled carry as cw_think._feel runs it: the sinking (and, on, the sliding) reflex, then the ease."""
    depth, prev, top, floor, still, sliding, rel, stall = 0.025, None, None, TK.EASE_FLOOR, 0.0, False, 0.0, 0
    for t in range(steps):
        rel = rel - (rate if depth < holds else 0.0)
        d_, sank = TK.sink_squeeze(prev, rel, depth)
        if on:
            top = rel if top is None else max(top, rel)
            if top - rel <= TK.STILL_TOL:
                still = depth
            if not sank:
                d_, sank = TK.slide_squeeze(top, rel, depth, still)
            top = rel if sank else top
            sliding = (not sank) and top - rel > TK.STILL_TOL
            if sank:
                floor = max(floor, d_)
        depth, prev = d_, rel
        stall += 1
        if not (on and sliding):
            depth, _ = TK.ease_squeeze(stall, depth, 1.0, floor if on else TK.EASE_FLOOR)
    return depth, -rel


ok = True
TK = think(False)
E = TK.ease_squeeze; N = TK.EASE_EVERY
a_ok = (TK.SLIDE is False and E(0, 0.02) == (0.02, False) and abs(E(N, 0.02)[0] - 0.019) < 1e-12
        and E(N, 0.0105)[0] == TK.EASE_FLOOR and E(N, TK.EASE_FLOOR) == (TK.EASE_FLOOR, False))
print(f"a. off by default; the ease without a floor as before: {a_ok}"); ok &= a_ok
S, tol = TK.slide_squeeze, TK.SLIDE_TOL
b_ok = (S(None, -0.01, 0.015) == (0.015, False) and S(0.0, -(tol - 1e-4), 0.015) == (0.015, False)
        and abs(S(0.0, -(tol + 5e-4), 0.015)[0] - 0.016) < 1e-12 and S(0.0, -(tol + 5e-4), 0.015)[1]
        and abs(S(0.0, -0.01, 0.015, plast=2.0)[0] - 0.017) < 1e-12 and S(0.0, -0.01, TK.SQUEEZE_CAP)[0] == TK.SQUEEZE_CAP
        and abs(S(0.0, -0.01, 0.012, still=0.015)[0] - 0.016) < 1e-12
        and E(N, 0.016, 1.0, 0.016) == (0.016, False) and abs(E(N, 0.018, 1.0, 0.015)[0] - 0.017) < 1e-12)
print(f"b. a fall over {tol * 1000:.0f} mm below the highest squeezes back to what held it still and 1 mm harder (capped); "
      f"the ease keeps its floor: {b_ok}")
ok &= b_ok
TK = think(True)
d_off, slid_off = carry(TK, False); d_on, slid_on = carry(TK, True)
c_ok = (TK.SLIDE is True and abs(d_off - TK.EASE_FLOOR) < 1e-12 and slid_off > 0.03
        and 0.015 <= d_on <= 0.016 and slid_on < 0.010)
print(f"c. a slow slide: off, eased to {d_off * 100:.1f} cm and slid {slid_off * 1000:.0f} mm (out of the grip); on, "
      f"held at {d_on * 100:.1f} cm after sliding {slid_on * 1000:.1f} mm: {c_ok}"); ok &= c_ok
think(False)
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
