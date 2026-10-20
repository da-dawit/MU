"""Unit checks for MU's thought experiments (mu_probe; math/19 §2.2), seconds on a CPU:
  PYTHONPATH=. python scripts/check_probe.py

In a toy scene whose physics is plain rules (toy_physics; the learned models take its place on the box), MU's
imagined experiments must find each relation, and only the true ones:
  free        a cube on the floor, a cube on that cube, a stick
  constrained a drawer-like box that slides only along x (its axis found)
  fixed       a bolted block
  unliftable  a heavy block: pushed, it moves; lifted, it will not come up
  supports    the lower cube holds up the upper one (remove it in imagination, and the upper falls)
  moves with  pushing the lower cube carries the upper one
  tool        the stick, held, can push the cube; nothing can push the bolted block
"""
from __future__ import annotations

import math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import mu_probe as MP                                         # noqa: E402
from toy_physics import ToyPhysics                                               # noqa: E402

ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []


def box(size, pos, yaw=0.0):
    b = np.zeros(16); b[0:3] = size; b[3:6] = pos; b[6:10] = [0, 0, math.sin(yaw / 2), math.cos(yaw / 2)]
    return b


names = ["cube", "cube on top", "drawer", "heavy block", "stick", "bolted block"]
mov = np.stack([box([0.05] * 3, [0.00, -0.06, 0.025]), box([0.05] * 3, [0.00, -0.06, 0.075]),
                box([0.06, 0.04, 0.04], [0.14, 0.08, 0.02]), box([0.05] * 3, [-0.14, 0.08, 0.025]),
                box([0.16, 0.02, 0.02], [-0.05, -0.20, 0.01]), box([0.04] * 3, [0.14, -0.12, 0.02])])
wm = ToyPhysics(["free", "free", "constrained", "heavy", "free", "fixed"], axes={2: (1.0, 0.0)})
tips = np.array([[-0.059, 0.159, 0.056], [0.167, -0.028, 0.056], [-0.108, -0.131, 0.056]])
t0 = time.time()
g = MP.probe(wm, None, mov, np.zeros((0, 10)), tips)
dt = time.time() - t0

res.append(ok(all(g.has("free", i) for i in (0, 1, 4)) and g.has("free", 3) and not g.has("free", 2) and not g.has("free", 5),
              "free: the cube, the cube on top, the stick and the heavy block move wherever they are pushed; the drawer "
              "and the bolted block do not"))
ax = g.axis.get(2, np.zeros(2))
res.append(ok(g.has("constrained", 2) and abs(abs(ax[0]) - 1) < 0.05 and len([k for k in g.rel if k[0] == "constrained"]) == 1,
              f"constrained: the drawer moves only along ({ax[0]:+.2f}, {ax[1]:+.2f}); nothing else is constrained"))
res.append(ok(g.has("fixed", 5) and len([k for k in g.rel if k[0] == "fixed"]) == 1, "fixed: only the bolted block never moves"))
res.append(ok(g.has("unliftable", 3) and all(g.has("liftable", i) for i in (0, 1, 4)) and not g.has("liftable", 3),
              "lifting: the cubes and the stick come up when pinched; the heavy block, though it can be pushed, will not"))
sup = [k for k in g.rel if k[0] == "supports" and g.rel[k] >= 0.5]
res.append(ok(sup == [("supports", 0, 1)], f"supports: only the lower cube holds up the upper one (found {sup})"))
res.append(ok(g.has("moves_with", 1, 0) and not g.has("moves_with", 0, 1),
              "moves with: pushing the lower cube carries the upper one; pushing the upper one leaves the lower"))
res.append(ok(g.has("tool", 4, 0) and not any(g.has("tool", x, 5) for x in range(6)),
              "tool: the stick, held, can push the cube; nothing can push the bolted block"))
lines = g.describe(names)
res.append(ok(len(lines) > 5 and dt < 5.0, f"the graph in words ({len(g.rel)} relations from {6 * 8 + 6 + 6 + 20} imagined "
              f"experiments in {dt:.2f} s):\n      " + "\n      ".join(lines)))
print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)
