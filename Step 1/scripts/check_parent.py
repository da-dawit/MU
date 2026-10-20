"""Unit checks for the parent (mu_parent; math/19 §2.8, F8 and F10 in miniature), seconds on a CPU:
  PYTHONPATH=. python scripts/check_parent.py

  shown        a parent who has lifted a heavy block shows the child; the child's first lift of a like block carries
               the felt weight from the first moment, is up sooner than a child never shown, and names the parent's
               story as its analog
  fair         the parent shows only the tasks it is allowed to teach: a story of a test task is never shown
  referencing  the parent once dropped a block with a grip; the child, looking to the parent, feels that and grips
               otherwise, with no failure of its own
  weaning      the parent answers more when the child is in trouble, and less as it grows
"""
from __future__ import annotations

import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_think as TK                                        # noqa: E402
from step1.external import mu_gut as MG                                           # noqa: E402
from step1.external import mu_parent as MPa                                       # noqa: E402
from step1.external import mu_story as MS                                         # noqa: E402
from toy_pinch import Pinch, pinch_episode, gbox, NOFIX                          # noqa: E402
from toy_physics import ToyPhysics                                               # noqa: E402

ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []
AIR = np.stack([gbox(0, 0, 0.15)]); mem = TK.Memory(); mem.write(pinch_episode()); toy = ToyPhysics(["free"])


def mind(stories=None, gut=None, task="toytrain", seed=0):
    return MG.GutThinker(None, None, mem, 1, imagine_on=False, hold_i=0.3, stories=stories or MS.StoryMemory(),
                         gut=gut, probe_model=toy, task=task, rng=np.random.default_rng(seed))


def live(m, sag=0.012, steps=150):
    w = Pinch(1, [0.0, 0.0, 0.0325], sag=sag); m.reset(w.ob(AIR, NOFIX)); first, up = None, None
    for t in range(steps):
        a = m.act(w.ob(AIR, NOFIX)); w.step(a)
        if first is None and m.plan is not None and int(m.phase[0]) == TK.LIFT:
            first = float(m.load[0])
        if up is None and np.linalg.norm(w.blk[0, 3:6].numpy() - AIR[0, 3:6]) < 0.015:
            up = t
    m.finish(w.ob(AIR, NOFIX))
    return first or 0.0, up


# the parent's own life: a heavy block in a training task, and one in a test task it must never show
grown = mind(task="toytrain"); live(grown)
test_m = mind(stories=grown.stories, gut=grown.intuition, task="toytest"); live(test_m)
parent = MPa.Parent(grown)

# shown
child_stories = MS.StoryMemory()
n = parent.show(child_stories, tasks={"toytrain"})
child = mind(stories=child_stories); l_c, up_c = live(child)
alone = mind(); l_a, up_a = live(alone)
named = child_stories.stories[-1].info.get("analog", "")
res.append(ok(n >= 1 and l_c > 0.008 and l_a == 0.0 and up_c < up_a and named.startswith("the parent:"),
              f"shown: {n} story shown; the child's first lift carried {1000 * l_c:.0f} mm of felt weight from the start "
              f"and was up at step {up_c}, against {1000 * l_a:.0f} mm and step {up_a} for a child never shown; it named "
              f"'{named}'"))

# fair
shown_tasks = {s.source.split(" world ")[0] for s in child_stories.stories if s.source.startswith("the parent:")}
res.append(ok(all("toytest" not in s.source for s in child_stories.stories if s.source.startswith("the parent:"))
              and any("toytest" in s.source for s in grown.stories.stories),
              f"fair: the parent's memory holds a test task's story, but only {sorted(shown_tasks)} was shown"))

# referencing: the parent once dropped a block with the grip a child would choose
ob = Pinch(1, [0.0, 0.0, 0.0325]).ob(AIR, NOFIX)
naive = mind(seed=7); naive.reset(ob); naive.act(ob); c0 = naive.chosen[0]
burnt = mind(seed=7); burnt.reset(ob); burnt._ob = ob; burnt.graph[0] = burnt._see(ob, 0)
burnt.intuition.write(burnt._x(0, (0, c0["subgoal"], c0)), -1.0, 1.0)           # the parent's bad experience
mom = MPa.Parent(burnt)
kid = mind(seed=7); kid.reset(ob); shared = mom.refer(kid, ob, 0); kid.act(ob); c1 = kid.chosen[0]
moved = abs(float(np.mean(c1["hfrac"])) - float(np.mean(c0["hfrac"]))) + abs(c1["depth"] - c0["depth"]) * 10
res.append(ok(shared >= 1 and moved > 0.02,
              f"referencing: looking to the parent, the child took {shared} felt instance(s) and gripped at height "
              f"{np.mean(c1['hfrac']):.2f}, squeeze {1000 * c1['depth']:.1f} mm, where it would have gripped at "
              f"{np.mean(c0['hfrac']):.2f}, {1000 * c0['depth']:.1f} mm: no failure of its own"))

# weaning
rng = np.random.default_rng(0)
p = lambda trouble, age: np.mean([parent.helps(trouble, age, rng) for _ in range(4000)])
young_calm, young_stuck, old_stuck = p(0, 0.0), p(2, 0.0), p(2, 3000.0)
res.append(ok(young_stuck > young_calm and old_stuck < young_stuck / 3,
              f"weaning: the parent answers a young child {young_calm:.0%} of the time when it is calm and "
              f"{young_stuck:.0%} when it is stuck; a grown one, stuck, {old_stuck:.0%}"))

print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)
