"""Checks MU_GRASP_HIGH (OBS 5.245; mw_motor.OFF_Z), in seconds, without the simulator:
  python scripts/check_mw_grasp_high.py
a. off (the default): the pads close between -2 and +4 cm against the thing's point, and new and changed ways are
   drawn exactly as before (the same random stream as MU_GRASP_HIGH=0);
b. on: new grasps are drawn up to 10 cm above the point (a lid held by its handle: probe_mw_grasp_height.py), every
   one within the range, and changed ways never leave it;
c. on, with MU_MOTOR_PARTS: a grasp at the handle's height (+8 cm) and one near the point (+2 cm) fall in different
   bins of the height part, so the motor gut can learn which one holds a thing.
"""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def motor(high, parts=0):
    os.environ["MU_GRASP_HIGH"] = high
    os.environ["MU_MOTOR_PARTS"] = str(parts)
    from step1.external import mw_motor
    return importlib.reload(mw_motor)


def draws(M, n=400, seed=0):
    rng = np.random.default_rng(seed); out = []
    for i in range(n):
        th = M.Motor.sample("carry_over", rng); out.append(th)
        out.append(M.Motor.perturb("carry_over", th, rng))
    return out


ok = True
off_default, off_zero = motor(""), None
A = draws(off_default); Z = off_default.OFF_Z
off_zero = motor("0"); B = draws(off_zero)
same = all(np.allclose(a["off"], b["off"]) and a["clear"] == b["clear"] and a["lift"] == b["lift"] for a, b in zip(A, B))
a_ok = Z == (-0.02, 0.04) and same and all(Z[0] <= th["off"][2] <= Z[1] for th in A)
print(f"a. off by default: pads at -2 to +4 cm, draws as with MU_GRASP_HIGH=0: {a_ok}"); ok &= a_ok
on = motor("1"); C = draws(on, n=2000); z = np.array([th["off"][2] for th in C])
b_ok = on.OFF_Z == (-0.02, 0.10) and z.min() >= -0.02 and z.max() <= 0.10 and (z > 0.06).mean() > 0.25 and z.min() < 0.0
print(f"b. on: grasps drawn from {z.min():+.3f} to {z.max():+.3f} m, {np.mean(z > 0.06):.0%} above +6 cm, none outside: {b_ok}")
ok &= b_ok
onp = motor("1", parts=1)
th_hi = dict(off=np.array([0.0, 0.0, 0.08]), clear=0.06, lift=0.1); th_lo = dict(off=np.array([0.0, 0.0, 0.02]), clear=0.06, lift=0.1)
ph, pl = onp.Motor.parts("carry_over", th_hi), onp.Motor.parts("carry_over", th_lo)
c_ok = ph[2] != pl[2] and ph[:2] == pl[:2] and ph[3:] == pl[3:]
print(f"c. on, with the parts: +8 cm and +2 cm fall in different height bins ({ph[2]} and {pl[2]}), the rest alike: {c_ok}")
ok &= c_ok
motor("0")
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
