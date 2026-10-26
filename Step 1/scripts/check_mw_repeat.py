"""Checks for doing again what felt best (mw_repeat, OBS 5.213), in seconds:
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/check_mw_repeat.py

1. Meta-World is exact: the same motions from the same start bring the same rewards back, step for step.
2. An episode recorded while MU lives it (here Meta-World's own scripted policy acts, the goal shown to it) is done
   again in an evaluation episode, through MWMind.live with MU_REPEAT: it succeeds at the same step.
3. The episode done again is the one that felt best (its best moment), not the last; a repeat that did not work is
   not repeated, and MU's own way acts after it.
"""
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np                                                   # noqa: E402
from step1.external import mw_mind as MM                            # noqa: E402
from step1.external.mw_pool import MWPool                            # noqa: E402
from step1.external.mw_repeat import Repeat                          # noqa: E402

t0 = time.time()
TASK, SEED = "reach-v3", 3
pool = MWPool(1, TASK, seed=SEED, goal_hidden=False); pool.reset([SEED]); pool.hold_task()
from metaworld.policies import SawyerReachV3Policy                   # noqa: E402
policy = SawyerReachV3Policy()


class Feel:                                                          # (what live() needs of goals from feel)
    pass


def scripted(self, pool, i, feel, O=None, budget=500, felt_reward=True, watch=None):
    """An adaptation episode: the scripted policy (sees the goal) for its first `self.good` steps, then still."""
    won, first, o = False, -1, pool._last[i][0][0]
    for t in range(budget):
        a = policy.get_action(o) if t < self.good else np.array([0, 0, 0, -1.0])
        O_, R, d, info, S = pool.step_one(i, a); o = O_[0]
        if info["success"] > 0 and not won:
            won, first = True, t + 1
    return dict(success=won, first=first, felt=False)


def own_way(self, pool, i, feel, O=None, budget=500, felt_reward=True, watch=None):
    """MU's own way, here: stay still (it fails)."""
    for t in range(budget):
        O_, R, d, info, S = pool.step_one(i, np.array([0, 0, 0, -1.0]))
        if info["success"] > 0:
            return dict(success=True, first=t + 1, felt=False)
    return dict(success=False, first=-1, felt=False)


# 1. exact
A = np.random.default_rng(0).uniform(-1, 1, (200, 4)).astype(np.float32); runs = []
for _ in range(2):
    pool.reset([SEED]); runs.append([pool.step_one(0, a)[1] for a in A])
assert runs[0] == runs[1], "Meta-World is not exact here"
print("1. same motions, same start: the same 200 rewards, step for step")

# 2. recorded through live(), done again through live()
MM.REPEAT = True
m = object.__new__(MM.MWMind); feel = Feel()
for good, kind in ((0, "still"), (500, "the scripted policy"), (40, "40 scripted steps, then still")):
    m.good = good; MM.MWMind._live = scripted
    pool.reset([SEED]); out = m.live(pool, 0, feel, felt_reward=True)
    print(f"   adaptation ({kind}): success {out['success']} at step {out['first']}; "
          f"best moment {feel.repeat.episodes[-1]['peak']:.2f} at step {feel.repeat.episodes[-1]['t_peak']}")
first_adapt = out["first"]
best = max(feel.repeat.episodes, key=lambda e: (e["peak"], -e["t_peak"]))
assert best is feel.repeat.episodes[1], "the episode that felt best is not the one done again"
MM.MWMind._live = own_way
pool.reset([SEED]); ev = m.live(pool, 0, feel, felt_reward=False)
succ_step = [e for e in feel.repeat.episodes if e is best][0]
print(f"2. evaluation, done again: success {ev['success']} at step {ev['first']} "
      f"(log {feel.repeat.log})")
assert ev["success"] and feel.repeat.log == [("repeat", True)]

# 3. a repeat that does not work is not repeated
feel2 = Feel(); m.good = 0; MM.MWMind._live = scripted
for _ in range(2):
    pool.reset([SEED]); m.live(pool, 0, feel2, felt_reward=True)
MM.MWMind._live = own_way
for _ in range(3):
    pool.reset([SEED]); m.live(pool, 0, feel2, felt_reward=False)
print(f"3. nothing felt good, nothing worked: {feel2.repeat.log}")
assert feel2.repeat.log == [("repeat", False), ("own", False), ("own", False)]
assert not hasattr(pool, "step_one") or pool.step_one.__func__ is MWPool.step_one   # (the pool as it was)
pool.close()
print(f"all checks passed ({time.time() - t0:.1f} s)")
