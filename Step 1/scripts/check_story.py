"""Unit checks for felt causal stories and isomorphic thinking (mu_story; math/19 §2.3–2.4), seconds on a CPU:
  PYTHONPATH=. python scripts/check_story.py

Each scene's graph is found by MU's own thought experiments (mu_probe), in toy physics; the learned models take its
place on the box.
  structure   a story ("a stick, held, pushed the cube") maps onto a scene that looks different (other sizes, turned
              90 degrees, objects in another order) by what things do: the stick is bound as the tool, not the heavy
              block that could also push but cannot be lifted
  not surface the same story maps worse onto a scene that looks almost the same but where the stick is bolted down
  inference   the mapped story says what to do here: pinch the stick, push the cube with it
  recall      from memory, each scene recalls the story whose structure fits: a drawer recalls the drawer story (along
              its own axis); a lone cube recalls the lifting story; the tool scene recalls the stick story
"""
from __future__ import annotations

import math, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import mu_probe as MP                                         # noqa: E402
from step1.external import mu_story as MS                                         # noqa: E402
from toy_physics import ToyPhysics                                               # noqa: E402

ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []
TIPS = np.array([[-0.059, 0.159, 0.056], [0.167, -0.028, 0.056], [-0.108, -0.131, 0.056]])


def box(size, pos, yaw=0.0):
    b = np.zeros(16); b[0:3] = size; b[3:6] = pos; b[6:10] = [0, 0, math.sin(yaw / 2), math.cos(yaw / 2)]
    return b


def scene(objs, kinds, axes=None):
    mov = np.stack(objs)
    return MP.probe(ToyPhysics(kinds, axes=axes or {}), None, mov, np.zeros((0, 10)), TIPS), mov


# the source: a stick, a cube, a heavy block; the stick, held, pushed the cube to its goal
g1, m1 = scene([box([0.16, 0.02, 0.02], [-0.05, -0.20, 0.01]), box([0.05] * 3, [0.00, -0.06, 0.025]),
                box([0.05] * 3, [-0.14, 0.08, 0.025])], ["free", "free", "heavy"])
stick = MS.Story(g1, roles={"target": 1, "tool": 0}, sentence=[("pinch", "tool"), ("push_with", "tool", "target")],
                 source="a stick, held, pushed the cube")
# looks different, works alike: other sizes, turned 90 degrees, another order (heavy, cube, stick)
g2, m2 = scene([box([0.06] * 3, [0.10, -0.12, 0.03]), box([0.04] * 3, [-0.06, 0.02, 0.02]),
                box([0.12, 0.02, 0.02], [-0.20, 0.06, 0.01], yaw=math.pi / 2)], ["heavy", "free", "free"])
# looks alike, works differently: the source's layout and sizes, but the stick is bolted down
g3, m3 = scene([box([0.16, 0.02, 0.02], [-0.05, -0.20, 0.01]), box([0.05] * 3, [0.00, -0.06, 0.025]),
                box([0.05] * 3, [-0.14, 0.08, 0.025])], ["fixed", "free", "heavy"])
k2, k3 = MS.map_story(stick, g2, target=1), MS.map_story(stick, g3, target=1)
names2 = ["heavy block", "cube", "stick"]
res.append(ok(k2.binding == {"target": 1, "tool": 2} and not k2.missing,
              "structure: " + k2.explain(stick, names2) + " (the heavy block could push too, but it cannot be lifted)"))
surf = lambda a, b: float(np.abs(a[:, 0:6] - b[:, 0:6]).sum())                  # what it looks like: sizes, places
res.append(ok(k2.score > k3.score and surf(m1, m3) < surf(m1, m2),
              f"not surface: the bolted-stick scene looks {surf(m1, m3):.2f} from the source and the turned one "
              f"{surf(m1, m2):.2f}, yet the story maps onto the turned one with score {k2.score:.2f} and onto the "
              f"look-alike with {k3.score:.2f} ({len(k3.missing)} relations missing there)"))
plan = MS.infer(stick, k2)
res.append(ok(plan == [("pinch", 2), ("push_with", 2, 1)],
              f"inference: here, {[(v, *[names2[i] for i in a]) for v, *a in plan]}"))

# memory: three stories; each scene recalls the one whose structure fits
gd, md = scene([box([0.06, 0.04, 0.04], [0.14, 0.08, 0.02]), box([0.05] * 3, [-0.10, -0.10, 0.025])],
               ["constrained", "free"], axes={0: (1.0, 0.0)})
drawer = MS.Story(gd, roles={"target": 0}, sentence=[("push_along", "target")], source="a drawer slid along its axis")
gp, mp_ = scene([box([0.05] * 3, [0.05, 0.05, 0.025])], ["free"])
pick = MS.Story(gp, roles={"target": 0}, sentence=[("pinch", "target"), ("lift", "target"), ("carry", "target")],
                source="a cube was picked up and carried")
mem = MS.StoryMemory()
for s_ in (stick, drawer, pick):
    mem.write(s_)
gq, _ = scene([box([0.04, 0.07, 0.04], [-0.12, 0.02, 0.02]), box([0.05] * 3, [0.12, -0.10, 0.025])],
              ["constrained", "free"], axes={0: (0.0, 1.0)})                     # a drawer along y, elsewhere
gl, _ = scene([box([0.045] * 3, [-0.08, 0.10, 0.0225])], ["free"])               # a lone cube
r_dr, r_lone, r_tool = mem.recall(gq, target=0), mem.recall(gl, target=0), mem.recall(g2, target=1)
ax = gq.axis.get(0, np.zeros(2))
res.append(ok(r_dr[0][0] is drawer and abs(abs(ax[1]) - 1) < 0.05 and r_lone[0][0] is pick and r_tool[0][0] is stick,
              f"recall: a drawer along ({ax[0]:+.1f}, {ax[1]:+.1f}) recalls '{r_dr[0][0].source}'; a lone cube recalls "
              f"'{r_lone[0][0].source}'; the turned tool scene recalls '{r_tool[0][0].source}'"))

print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)
