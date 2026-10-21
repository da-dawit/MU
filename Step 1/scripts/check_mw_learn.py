"""Checks for MU's learning on the Sawyer before the box (ADR-E64), seconds, in the real simulator:
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/check_mw_learn.py

  record   every step MU takes (real, and in-place experiments) is written in cw_objworld's training format, and
           MU's world and hand models (ObjectWorld, HandWorld, reused) learn from it: a few steps lower their loss
  felt     lowering the open hand along the way and around the goal gives a felt height map of the scene's solids;
           a wall in the way is found from it, as the simulator's own geometry says, with no geometry given. Known
           limit, printed: a goal inside a cabinet (shelf-place) cannot be held by a height map felt from above
"""
from __future__ import annotations

import os, sys, time, warnings
import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import mw_mind as MM                                         # noqa: E402
from step1.external import mw_probe as MP                                        # noqa: E402
from step1.external.mw_felt import FeltMap, touch, felt_goal_relations, places_to_touch   # noqa: E402
from step1.external.mw_pool import MWPool                                        # noqa: E402
from step1.external.mw_record import Record                                      # noqa: E402
from step1.external.cw_objworld import ObjectWorld, HandWorld, delta_objects     # noqa: E402

ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []; t0 = time.time()

# record: a thought experiment in place and a real carry, written down; the models learn from them
pool = MWPool(1, "push-v3", seed=3); O, _ = pool.reset([3]); rec = Record(); pool.recorder = rec
MP.probe_world(pool, 0)                                                     # in-place experiments (restored after)
m = MM.MWMind(*MM.play(pool, [0])[:2]); out = m.attempt(pool, 0, O[0])     # play in place, then a real attempt
D = rec.arrays(); d = D[1]; n_tr = len(d["cmd"])
T = lambda x: torch.as_tensor(x)
wm, hw = ObjectWorld(K=2, h=64, m=32), HandWorld(K=2, h=64, m=32)
mov, fix, tips, cmd, mov2, tips2 = (T(d[k]) for k in ("mov", "fix", "tips", "cmd", "mov2", "tips2"))
dd = delta_objects(mov, mov2); dt = tips2 - tips
wm.fit_norm(mov, fix, tips, cmd, dd); hw.fit_norm(mov, fix, tips, cmd, dt)
opt = torch.optim.Adam(list(wm.parameters()) + list(hw.parameters()), 3e-3); losses = []
for it in range(60):
    j = torch.randint(0, n_tr, (256,))
    l = wm.loss(mov[j], fix[j], tips[j], cmd[j], dd[j]) + hw.loss(mov[j], fix[j], tips[j], cmd[j], dt[j])
    opt.zero_grad(); l.backward(); opt.step(); losses.append(float(l))
res.append(ok(n_tr > 1000 and d["mov"].shape[1:] == (1, 16) and d["cmd"].shape[1:] == (9,)
              and np.mean(losses[-10:]) < 0.7 * np.mean(losses[:10]),
              f"record: {n_tr} transitions (mov {d['mov'].shape[1:]}, tips {d['tips'].shape[1:]}, cmd "
              f"{d['cmd'].shape[1:]}); world and hand models' loss {np.mean(losses[:10]):.2f} -> {np.mean(losses[-10:]):.2f}"))
pool.close()

# felt: touch along the way and around the goal; the goal's situation from touch against the simulator's
agree = []
for task, key in (("shelf-place-v3", "goal_raised"), ("push-wall-v3", "straight_blocked")):
    pool = MWPool(1, task, seed=0); O, _ = pool.reset([0]); pool.hold_task(); u = pool.envs[0].unwrapped
    p, goal = MM._pos(u, 0), O[0, 36:39].copy(); oracle, _ = MP.goal_relations(pool, 0, 0, goal)
    fmap = FeltMap(); n = touch(pool, 0, fmap, places_to_touch(p, goal))
    half = np.array([0.02, 0.02, p[2] if p[2] > 0.005 else 0.02])
    felt, _ = felt_goal_relations(fmap, p, half, goal)
    agree.append((task, key, key in felt, key in oracle, sorted(felt), n, len(fmap)))
    pool.close()
wall = [a for a in agree if a[0] == "push-wall-v3"][0]; shelf = [a for a in agree if a[0] == "shelf-place-v3"][0]
res.append(ok(wall[2] and wall[3],
              f"felt: push-wall: the wall in the way, found by touch ({sorted(wall[4])}, {wall[5]} steps, {wall[6]} "
              f"places), as the simulator's geometry says"))
print(f"     known limit: shelf-place: the goal is inside a cabinet, under a board; a height map felt from above cannot "
      f"hold it (felt {shelf[4]}; the simulator: raised). Touch from the side would.")

print(f"\n{sum(res)} of {len(res)} checks pass ({time.time() - t0:.0f} s)")
sys.exit(0 if all(res) else 1)
