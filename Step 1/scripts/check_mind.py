"""Unit checks for MU-3 with lifelong felt causal stories (mu_mind; math/19 §2.3–2.6), seconds on a CPU:
  PYTHONPATH=. python scripts/check_mind.py

The toy world (toy_pinch, a heavy block the hand sags under); thought experiments in toy physics (the learned models
take its place on the box).
  habit       with no stories, MU is MU-3 v8 exactly
  weight      the second time MU meets a block like one it has lifted, the lift carries the felt weight from the first
              moment (people set the next lift from the last: Johansson & Westling 1988), and it is up sooner
  gut         a grip that once dropped a block is felt as bad, and a different grip is chosen
  faithful    the choice names the story it came from; without that story, MU does otherwise (K4)
  structure   a story about a drawer lends nothing to a free block: it does not map
"""
from __future__ import annotations

import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_think as TK                                        # noqa: E402
from step1.external import mu_mind as MM                                          # noqa: E402
from step1.external import mu_story as MS                                         # noqa: E402
from step1.external import mu_probe as MP                                         # noqa: E402
from toy_pinch import Pinch, pinch_episode, gbox, NOFIX                          # noqa: E402
from toy_physics import ToyPhysics                                               # noqa: E402

ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []
AIR = np.stack([gbox(0, 0, 0.15)])
mem = TK.Memory(); mem.write(pinch_episode())
toy = ToyPhysics(["free"])                    # weight is invisible to thought: the probe sees a free, liftable block


def live(mind, sag, steps=150, start=(0.0, 0.0, 0.0325)):
    """One episode: the lift's felt load at its first step, steps until the block is at its goal, the targets."""
    w = Pinch(1, list(start), sag=sag); mind.reset(w.ob(AIR, NOFIX)); first_load, up, A = None, None, []
    for t in range(steps):
        a = mind.act(w.ob(AIR, NOFIX)); A.append(a); w.step(a)
        if first_load is None and mind.plan is not None and int(mind.phase[0]) == TK.LIFT:
            first_load = float(mind.load[0])
        if up is None and np.linalg.norm(w.blk[0, 3:6].numpy() - AIR[0, 3:6]) < 0.015:
            up = t
    if isinstance(mind, MM.StoryThinker):
        mind.finish(w.ob(AIR, NOFIX))
    return first_load, up, np.stack(A)


# habit: no stories, no thought experiments -> MU-3 v8
_, _, A0 = live(TK.Thinker(None, None, mem, 1, imagine_on=False, hold_i=0.3), 0.012)
_, _, A1 = live(MM.StoryThinker(None, None, mem, 1, imagine_on=False, hold_i=0.3, probe=False), 0.012)
res.append(ok(np.array_equal(A0, A1), "habit: with no stories and no thought experiments, MU is MU-3 v8 exactly"))

# weight: a heavy block lifted once; the next like it is lifted with its weight felt from the start
stories = MS.StoryMemory()
l1, up1, _ = live(MM.StoryThinker(None, None, mem, 1, imagine_on=False, hold_i=0.3, stories=stories, probe_model=toy,
                                  task="toy"), 0.012)
m2 = MM.StoryThinker(None, None, mem, 1, imagine_on=False, hold_i=0.3, stories=stories, probe_model=toy, task="toy")
l2, up2, _ = live(m2, 0.012)                                                    # the same start: only memory differs
named = stories.stories[-1].info.get("analog", "")
res.append(ok(len(stories) >= 2 and (l1 or 0) == 0 and (l2 or 0) > 0.008 and up2 is not None and up1 is not None
              and up2 < up1,
              f"weight: the first heavy block's lift began with no felt load and was up at step {up1}; the next like "
              f"it began with {1000 * (l2 or 0):.0f} mm of felt load and was up at step {up2} ({len(stories)} stories "
              f"written)"))

# faithful: the choice names its analog; without that story, MU lifts as if it had never felt the weight
alone = MS.StoryMemory()
for st in stories.stories:
    if st.source != named:
        alone.write(st)
l3, up3, _ = live(MM.StoryThinker(None, None, mem, 1, imagine_on=False, hold_i=0.3, stories=alone, probe_model=toy,
                                  task="toy"), 0.012)
res.append(ok(named.startswith("toy world 0 attempt") and (l3 or 0) == 0,
              f"faithful: the second lift named its analog ('{named}'); with that story removed, the lift begins with "
              f"{1000 * (l3 or 0):.0f} mm of felt load (K4)"))

# gut: a grip that dropped a block is felt as bad
ob = Pinch(1, [0.0, 0.0, 0.0325]).ob(AIR, NOFIX)
probe_m = MM.StoryThinker(None, None, mem, 1, imagine_on=False, stories=MS.StoryMemory(), probe_model=toy)
probe_m.reset(ob); probe_m.act(ob); h0, d0 = float(np.mean(probe_m.chosen[0]["hfrac"])), float(probe_m.chosen[0]["depth"])
g0 = MP.probe(toy, None, ob["movable"][0], ob["fixed"][0], ob["tips"][0])
bad = MS.StoryMemory(); st = MS.Story(g0, roles={"target": 0}, sentence=[("pinch", "target"), ("lift", "target")],
                                      valence=-1.0, source="a grip that dropped the block")
st.info = dict(felt=dict(depth=d0, load=0.0, hfrac=h0, rate=0.004), size=ob["movable"][0, 0, 0:3].copy()); bad.write(st)
gm = MM.StoryThinker(None, None, mem, 1, imagine_on=False, stories=bad, probe_model=toy); gm.reset(ob); gm.act(ob)
h1, d1 = float(np.mean(gm.chosen[0]["hfrac"])), float(gm.chosen[0]["depth"])
res.append(ok(abs(h1 - h0) > 0.02 or abs(d1 - d0) > 0.001,
              f"gut: with no memory MU picks the grip at height {h0:.2f}, squeeze {1000 * d0:.1f} mm; after a story in "
              f"which that grip dropped the block, it picks height {h1:.2f}, squeeze {1000 * d1:.1f} mm"))

# structure: a drawer's story lends nothing to a free block
drawer_world = ToyPhysics(["constrained"], axes={0: (1.0, 0.0)})
gd = MP.probe(drawer_world, None, ob["movable"][0], ob["fixed"][0], ob["tips"][0])
dm = MS.StoryMemory(); sd = MS.Story(gd, roles={"target": 0}, sentence=[("push_along", "target")], valence=1.0,
                                     source="a drawer slid along its axis")
sd.info = dict(felt=dict(depth=0.02, load=0.02, hfrac=0.3, rate=0.004), size=ob["movable"][0, 0, 0:3].copy()); dm.write(sd)
sm = MM.StoryThinker(None, None, mem, 1, imagine_on=False, stories=dm, probe_model=toy); sm.reset(ob); sm.act(ob)
res.append(ok(not sm.lent[0] and sm.analog[0] is None,
              "structure: a drawer's story (it moves only along its axis, and does not come up) lends nothing to a "
              "free block that lifts: it does not map"))

print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)
