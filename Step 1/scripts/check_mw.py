"""Unit checks for MU's Meta-World adapter (mw_objects, mw_pool; ADR-E58), seconds on a CPU:
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/check_mw.py

  layout     the objects a task has (one in pick-place, two in stick-push), the goal seen or hidden (ML45's way)
  pads       the pads' positions from the robot's proprioception, and how well Meta-World's 39 numbers alone predict them
  velocity   a pushed object's velocity and spin, from the two frames the state stacks
  touch      in a real grasp (Meta-World's scripted pick-place policy), both pads feel the object, as Meta-World's own
             grasp test says, and nothing is felt before contact
  felt size  closing on the puck, the pads feel its radius (2 cm)
  schema     MU's fingertip targets become the Sawyer's action: the hand follows the pads' mean move; the gripper
             closes when the pads' targets narrow and opens when they widen
"""
from __future__ import annotations

import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import mw_objects as MO                                     # noqa: E402
from step1.external.mw_pool import MWPool                                        # noqa: E402

ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []
rng = np.random.default_rng(0)

# layout
lay = {}
for task in ("pick-place-v3", "stick-push-v3", "reach-v3"):
    p = MWPool(2, task); O, S = p.reset([0, 1]); lay[task] = (p.layout.n_obj, MO.objects(O, S)["goal_known"].all()); p.close()
ph = MWPool(2, "door-lock-v3", goal_hidden=True); Oh, Sh = ph.reset([0, 1]); hidden = not MO.objects(Oh, Sh)["goal_known"].any(); ph.close()
res.append(ok(lay["pick-place-v3"] == (1, True) and lay["stick-push-v3"] == (2, True) and lay["reach-v3"][0] == 1 and hidden,
              f"layout: objects per task {[(t, v[0]) for t, v in lay.items()]}; goals seen in MT1, zeroed when hidden (door-lock)"))

# pads: proprioception vs what the 39 numbers alone imply
p = MWPool(4, "pick-place-v3"); O, S = p.reset(range(4)); err = []
for t in range(150):
    A = rng.uniform(-1, 1, (4, 4)).astype(np.float32)
    O, R, done, info, S = p.step(A, sense=True)
    est = MO.objects(O)["tips"]
    err.append(np.linalg.norm(est[:, :2] - S["tips"][:, :2], axis=-1).ravel())
err = np.concatenate(err) * 1000
res.append(ok(np.median(err) < 8.0, f"pads: from the hand and the opening alone, the pads are placed {np.median(err):.1f} mm "
              f"from where the robot feels them (median; 95th percentile {np.percentile(err, 95):.1f} mm) over 600 random steps"))

# velocity: push the puck along +y and read its motion from the stacked frames
O, S = p.reset(range(4)); ob = MO.objects(O, S)
vel = []
for t in range(120):
    ob = MO.objects(O, S); obj = ob["movable"][:, 0]; h = O[:, MO.HAND]
    tgt = obj[:, 3:6] + np.array([0.0, -0.05, 0.0]) if t < 50 else obj[:, 3:6] + np.array([0.0, 0.10, 0.0])
    tgt[:, 2] = max(0.03, 0.0) if t >= 30 else 0.10
    A = np.zeros((4, 4), np.float32); A[:, 0:3] = np.clip((tgt - h) / MO.ACTION_SCALE, -1, 1); A[:, 3] = 1.0
    O2, R, done, info, S = p.step(A, sense=True)
    o2 = MO.objects(O2, S)["movable"][:, 0]
    disp = o2[:, 3:6] - obj[:, 3:6]
    moving = np.linalg.norm(disp, axis=-1) > 2e-4
    if moving.any():
        v = o2[moving, 10:13]
        vel.append((v * disp[moving]).sum(-1) / np.maximum(np.linalg.norm(v, axis=-1) * np.linalg.norm(disp[moving], axis=-1), 1e-9))
    O = O2
cosv = np.concatenate(vel) if vel else np.array([0.0])
res.append(ok(len(cosv) > 20 and np.median(cosv) > 0.99, f"velocity: a pushed puck's velocity points along its motion "
              f"(median cosine {np.median(cosv):.3f} over {len(cosv)} moving steps)"))
p.close()

# touch and felt size: Meta-World's own scripted policy grasps the puck
from metaworld.policies import SawyerPickPlaceV3Policy                           # noqa: E402
p = MWPool(3, "pick-place-v3"); O, S = p.reset(range(3)); pol = SawyerPickPlaceV3Policy(); felt = MO.FeltExtent(p.layout.n_obj)
agree, before, both = [], [], np.zeros(3, bool)
for t in range(150):
    A = np.stack([pol.get_action(o) for o in O]).astype(np.float32)
    O, R, done, info, S = p.step(A, sense=True); felt.feel(O, S)
    mine = (S["touch_obj"][:, 0, 0] > 0) & (S["touch_obj"][:, 1, 0] > 0)
    theirs = np.array([bool(e.unwrapped.touching_main_object) for e in p.envs])
    agree.append(mine == theirs); both |= mine
    if t < 10:
        before.append(S["tip_force_cube"].sum())
agree = np.concatenate(agree)
r = felt.half[0]
res.append(ok(both.all() and agree.mean() > 0.95 and max(before) == 0.0,
              f"touch: in the scripted grasp both pads feel the puck in all 3 worlds, agreeing with Meta-World's own grasp "
              f"test on {agree.mean():.0%} of steps; nothing is felt before contact"))
res.append(ok(felt.touched[0].any() and abs(r[felt.touched[0]].min() - 0.02) < 0.008,
              f"felt size: closing on the puck, the pads feel half-extents {np.round(r * 1000, 1).tolist()} mm (touched axes "
              f"{felt.touched[0].tolist()}; the puck's radius is 20 mm)"))
p.close()

# schema: fingertip targets -> the Sawyer's action
p = MWPool(2, "pick-place-v3"); O, S = p.reset([0, 1]); ob = MO.objects(O, S)
tg = ob["tips"].copy(); tg[:, :, 0] += 0.01                                       # all tips 1 cm toward +x
A1 = MO.act(tg.reshape(2, 9), ob)
narrow = ob["tips"].copy(); narrow[:, 0, 1] += 0.01; narrow[:, 1, 1] -= 0.01     # pads 2 cm nearer each other
wide = ob["tips"].copy(); wide[:, 0, 1] -= 0.01; wide[:, 1, 1] += 0.01
A2, A3 = MO.act(narrow.reshape(2, 9), ob), MO.act(wide.reshape(2, 9), ob)
h0 = O[:, MO.HAND].copy()
for _ in range(10):
    O, *_ = p.step(A1)
moved = O[:, MO.HAND] - h0
res.append(ok(np.allclose(A1[:, 0], 1.0) and np.allclose(A1[:, 1:3], 0.0, atol=1e-6) and (moved[:, 0] > 0.003).all()
              and (A2[:, 3] == 1.0).all() and (A3[:, 3] == -1.0).all(),
              f"schema: 1 cm of pad targets toward +x is a full +x action, and the hand moves {moved[:, 0].mean() * 1000:.1f} mm "
              f"in 10 steps; narrowing pads close the gripper, widening open it"))
p.close()

print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)
