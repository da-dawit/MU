"""Unit checks for the gut feeling and the two minds teaching each other (mu_gut; math/19 §1, §2.6–2.7), seconds:
  PYTHONPATH=. python scripts/check_gut.py

The toy world; thought and imagination in toy physics (the learned models take its place on the box).
  habit            with an empty gut and no thought experiments, MU is MU-3 v8 exactly
  automatization   over a life of like lifts, more and more decisions are taken by the gut alone, success holds, and
                   imagined member-steps per decision fall (F1 in miniature; Logan 1988)
  gut first        one bad outcome with a grip is enough: the next choice moves away from it, before any model learns
                   (F3 in miniature; Bechara et al. 1997)
  surprise         right after a slip or a drop, MU thinks again in imagination even where its gut is sure
"""
from __future__ import annotations

import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_think as TK                                        # noqa: E402
from step1.external import mu_gut as MG                                           # noqa: E402
from step1.external import mu_story as MS                                         # noqa: E402
from toy_pinch import Pinch, pinch_episode, gbox, NOFIX                          # noqa: E402
from toy_physics import ToyPhysics                                               # noqa: E402

ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []
AIR = np.stack([gbox(0, 0, 0.15)])
mem = TK.Memory(); mem.write(pinch_episode())
toy = ToyPhysics(["free"])
rng = np.random.default_rng(0)


def episode(mind, start, steps=120, sag=0.0):
    w = Pinch(1, list(start), sag=sag); mind.reset(w.ob(AIR, NOFIX)); im0 = float(mind.imagined.sum())
    f0, s0 = getattr(mind, "n_fast", 0), getattr(mind, "n_slow", 0); A = []
    for t in range(steps):
        a = mind.act(w.ob(AIR, NOFIX)); A.append(a); w.step(a)
    if hasattr(mind, "finish"):
        mind.finish(w.ob(AIR, NOFIX))
    dec = (getattr(mind, "n_fast", 0) - f0) + (getattr(mind, "n_slow", 0) - s0)
    return dict(success=float(np.linalg.norm(w.blk[0, 3:6].numpy() - AIR[0, 3:6]) < 0.015),
                fast=(getattr(mind, "n_fast", 0) - f0) / max(dec, 1), cost=(float(mind.imagined.sum()) - im0) / max(dec, 1),
                A=np.stack(A))


# habit
e0 = episode(TK.Thinker(toy, None, mem, 1, n_recall=1, n_vary=3, H=20), (0.0, 0.0, 0.0325))
e1 = episode(MG.GutThinker(toy, None, mem, 1, n_recall=1, n_vary=3, H=20, probe=False), (0.0, 0.0, 0.0325))
res.append(ok(np.array_equal(e0["A"], e1["A"]), "habit: with an empty gut and no thought experiments, MU is MU-3 v8 exactly"))

# automatization over a life of like lifts
stories, gut = MS.StoryMemory(), MG.Gut()
life = []
for ep in range(10):
    start = (float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.03, 0.03)), 0.0325)
    m = MG.GutThinker(toy, None, mem, 1, n_recall=1, n_vary=3, H=20, stories=stories, gut=gut, probe_model=toy,
                      task="toy", rng=np.random.default_rng(ep))
    life.append(episode(m, start))
early, late = life[:2], life[-3:]
f_e, f_l = np.mean([x["fast"] for x in early]), np.mean([x["fast"] for x in late])
c_e, c_l = np.mean([x["cost"] for x in early]), np.mean([x["cost"] for x in late])
s_e, s_l = np.mean([x["success"] for x in early]), np.mean([x["success"] for x in late])
res.append(ok(f_e < 0.2 and f_l > 0.6 and s_l >= s_e and c_l * 5 <= c_e,
              f"automatization: the gut decided alone {f_e:.0%} of decisions in the first two episodes and {f_l:.0%} in "
              f"the last three; imagined member-steps per decision {c_e:.0f} -> {c_l:.0f}; success {s_e:.0%} -> {s_l:.0%} "
              f"({len(gut)} felt instances, {len(stories)} stories)"))

# gut first: one bad outcome with a grip moves the next choice away from it
ob = Pinch(1, [0.0, 0.0, 0.0325]).ob(AIR, NOFIX)
fresh = MG.GutThinker(toy, None, mem, 1, n_recall=1, n_vary=3, H=20, stories=MS.StoryMemory(), probe_model=toy,
                      rng=np.random.default_rng(5))
fresh.reset(ob); fresh.act(ob); c0 = fresh.chosen[0]
bad = MG.Gut(); bad.write(fresh._x(0, (0, c0["subgoal"], c0)), -1.0, 1.0)            # it dropped the block, once
again = MG.GutThinker(toy, None, mem, 1, n_recall=1, n_vary=3, H=20, stories=MS.StoryMemory(), gut=bad,
                      probe_model=toy, rng=np.random.default_rng(5))
again.reset(ob); again.act(ob); c1 = again.chosen[0]
moved = abs(float(np.mean(c1["hfrac"])) - float(np.mean(c0["hfrac"]))) + abs(c1["depth"] - c0["depth"]) * 10
res.append(ok(moved > 0.02, f"gut first: after one bad outcome with the grip at height {np.mean(c0['hfrac']):.2f}, "
              f"squeeze {1000 * c0['depth']:.1f} mm, the next choice is height {np.mean(c1['hfrac']):.2f}, squeeze "
              f"{1000 * c1['depth']:.1f} mm (no model changed)"))

# surprise: right after a slip, MU thinks again slowly, even with a sure gut
m = MG.GutThinker(toy, None, mem, 1, n_recall=1, n_vary=3, H=20, stories=stories, gut=gut, probe_model=toy)
w = Pinch(1, [0.0, 0.0, 0.0325]); m.reset(w.ob(AIR, NOFIX)); m.act(w.ob(AIR, NOFIX))
m.events[0].append("slip"); m.att[0]["ev0"] = 0 if m.att[0] is not None else 0
fast_before = m.n_fast; m.phase[0] = TK.DONE; m.act(w.ob(AIR, NOFIX))
res.append(ok(m.n_fast == fast_before and m.n_slow > 0,
              "surprise: right after a slip, the next decision is thought through in imagination, though the gut was sure"))

print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)
