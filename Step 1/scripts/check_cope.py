"""Unit checks for predicament memory and relief tagging (mu_gut; math/19 §2.6–2.7), seconds on a CPU:
  PYTHONPATH=. python scripts/check_cope.py

The machinery, checked directly. Its effect on learning (F4) is measured on the standard benchmarks:
  relief      a run of trouble (stall after stall with a low grip) ended by a higher grip: the way out is written under
              the predicament, as strongly as the trouble was long
  recognize   the same trouble with another object recalls that way out; another kind of trouble (tilting while
              carried) does not
  cope        recognized, the next thought grips as the way out did: higher on the block, from the start
"""
from __future__ import annotations

import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_think as TK                                        # noqa: E402
from step1.external import mu_gut as MG                                           # noqa: E402
from step1.external import mu_probe as MP                                         # noqa: E402
from step1.external import mu_story as MS                                         # noqa: E402
from toy_pinch import Pinch, pinch_episode, gbox, NOFIX                          # noqa: E402
from toy_physics import ToyPhysics                                               # noqa: E402

ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []
AIR = np.stack([gbox(0, 0, 0.15)]); mem = TK.Memory(); mem.write(pinch_episode()); toy = ToyPhysics(["free"])
ob = Pinch(1, [0.0, 0.0, 0.0325]).ob(AIR, NOFIX)
g = MP.probe(toy, None, ob["movable"][0], ob["fixed"][0], ob["tips"][0])

# relief: two failed attempts (stalls) with a low grip, then a higher grip that holds
pred = MG.Predicaments()
m = MG.GutThinker(None, None, mem, 1, imagine_on=False, stories=MS.StoryMemory(), predicaments=pred, probe_model=toy)
m.reset(ob)


def attempt(h, depth, events, valence_end_dist):
    """One attempt through the mind's own bookkeeping: open with grip (h, depth), feel `events`, close where the block
    ended `valence_end_dist` m from its goal."""
    m.att[0] = dict(block=0, roles={"target": 0}, graph=g, goal=AIR[0, 3:6].copy(), d0=0.1175, hfrac=h,
                    size=ob["movable"][0, 0, 0:3].copy(), phases={TK.CLOSE, TK.LIFT}, drops0=0, drops=0, analog="",
                    lent={}, ev0=len(m.events[0]), depth0=depth)
    m.feat[0] = MG.features(dict(hfrac=np.full(3, h), depth=depth, rate=0.004), {"release": False},
                            ob["movable"][0, 0, 0:3], g, 0)
    m.events[0].extend(events)
    done = ob["movable"].copy(); done[0, 0, 3:6] = AIR[0, 3:6] + np.array([0, 0, -valence_end_dist])
    m._close(dict(ob, movable=done), 0)


attempt(0.2, 0.010, ["stuck"], 0.1175)            # it would not come up
attempt(0.2, 0.011, ["stuck"], 0.1175)            # nor with a little more squeeze
attempt(0.45, 0.011, [], 0.0)                     # gripped high, it came up and reached the goal
ch = pred.change[-1] if len(pred) else np.zeros(2)
res.append(ok(len(pred) == 1 and abs(ch[1] - 0.25) < 1e-6 and abs(ch[0] - 0.001) < 1e-6 and pred.w[0] > 1.0,
              f"relief: after two stalls, the grip that held is written under the predicament: higher by {ch[1]:+.2f} "
              f"of the half-height, {1000 * ch[0]:+.1f} mm of squeeze, with weight {pred.w[0] if len(pred) else 0:.2f} "
              f"(the trouble was long)"))

# recognize: the same trouble with another object; another kind of trouble
other = (0.045, 0.045, 0.08)
key_same = MG.predicament(["stuck"], TK.LIFT, 0.0, g, 0)
key_other = MG.predicament(["tilt", "tilt", "tilt"], TK.CARRY, 0.0, g, 0)
c1, mass1 = pred.recall(key_same); c2, mass2 = pred.recall(key_other)
res.append(ok(mass1 > 0.5 and mass2 < 0.5,
              f"recognize: a stall like those recalls the way out (backed by {mass1:.2f}); tilting while carried, a "
              f"different trouble, does not ({mass2:.2f})"))

# cope: the next thought grips as the way out did
ob2 = Pinch(1, [0.0, 0.0, 0.04], size=other).ob(AIR, NOFIX)
fresh = MG.GutThinker(None, None, mem, 1, imagine_on=False, stories=MS.StoryMemory(), predicaments=MG.Predicaments(),
                      probe_model=toy, rng=np.random.default_rng(3))
fresh.reset(ob2); fresh.act(ob2); h_plain = float(np.mean(fresh.chosen[0]["hfrac"]))
cop = MG.GutThinker(None, None, mem, 1, imagine_on=False, stories=MS.StoryMemory(), predicaments=pred, probe_model=toy,
                    rng=np.random.default_rng(3))
cop.reset(ob2); cop.trouble[0] = dict(key=key_same, depth=0.010, hfrac=0.2, valence=-0.1, n=1); cop.act(ob2)
h_cope = float(np.mean(cop.chosen[0]["hfrac"]))
res.append(ok(h_cope - h_plain > 0.15 and "cope" in cop.events[0],
              f"cope: on a block of another shape, in that predicament, the next grip is at {h_cope:.2f} of the "
              f"half-height instead of {h_plain:.2f}: the remembered way out, at once"))

print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)
