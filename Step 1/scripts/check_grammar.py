"""Unit checks for the contact grammar on the Sawyer (mw_grammar; ADR-E58), seconds, in the real Meta-World simulator:
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/check_grammar.py

The same verbs, given each task's sentence by hand (choosing the sentence is analogy's job, mu_story), must do six
Meta-World tasks of different kinds on several goals each. Success is Meta-World's own: info["success"] at any step
of its 500.
"""
from __future__ import annotations

import os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import mw_objects as MO                                     # noqa: E402
from step1.external.mw_pool import MWPool                                        # noqa: E402
from step1.external.mw_grammar import Executor                                   # noqa: E402

TASKS = {
    "reach-v3": [("reach_goal",)],
    "push-v3": [("grasp", "target"), ("carry", "target")],      # a two-finger hand slides a puck by holding it
    "pick-place-v3": [("grasp", "target"), ("lift", "target"), ("carry", "target")],
    "button-press-topdown-v3": [("press", "target")],
    "drawer-close-v3": [("press", "target")],
    "drawer-open-v3": [("pull", "target")],
}
ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []; n = 4
for name, sentence in TASKS.items():
    t0 = time.time(); task = name.split(" ")[0]
    pool = MWPool(n, task); O, S = pool.reset(range(n)); felt = MO.FeltExtent(pool.layout.n_obj)
    ex = Executor(sentence, {"target": 0}, E=n); won = np.zeros(n, bool); first = np.full(n, -1)
    for t in range(500):
        ob = MO.objects(O, S, felt)
        A = ex.act(ob, S)
        O, R, done, info, S = pool.step(A, sense=True); felt.feel(O, S)
        s = np.array([i_["success"] for i_ in info]) > 0
        first[s & ~won] = t; won |= s
        if won.all():
            break
    pool.close()
    res.append(ok(won.mean() >= 0.75, f"{name:26s} {int(won.sum())}/{n} goals (first success at steps "
                  f"{first.tolist()}); events {[e[-1] if e else '-' for e in ex.events]}; {time.time() - t0:.1f} s"))
print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)
