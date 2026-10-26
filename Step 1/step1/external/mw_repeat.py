"""Doing again what felt best: the circular reaction (OBS 5.213). MU is Dawit Chun's idea.

  rep = Repeat()                        # one per task, kept with goals from feel (mw_feel.Feel.repeat)
  with rep.recording(pool, i): ...      # an adaptation episode: every motion MU makes, and how each step felt
  ep = rep.choose()                     # evaluation: the episode to do again, or None (MU's own way)
  out = rep.replay(pool, i, ep, budget) # ... done again: the same motions, the hand kept on its old path
  rep.done(success)                     # ... how the option acted on went (a repeat, or MU's own way)

An infant who kicks and sees the mobile over its cot shake kicks again, the same way: Piaget's secondary circular
reaction (stage 3 of sensorimotor intelligence), the reproduction of an interesting result by repeating the movement
that brought it, long before the infant understands why it worked (insight, mw_insight, is stage 5). In the
meta-test's adaptation episodes MU met Meta-World's success in 85% of the development goals (68-75% of ML45's test
goals) but kept it in evaluation far less often (OBS 5.213): it acts in evaluation on what it believes, and in most of
those goals it felt the success without understanding it (insight confirmed no cause), or the success never felt like
success at all (its reward stayed below what success felt like in practice, so nothing marked it).

1. **What felt best.** In every adaptation episode MU keeps every motion it made (the hand's place before the step and
   the action) and the reward it felt. The episode that felt best is the one whose best moment felt best (the reward
   is felt, success never told), the earliest such moment first. No threshold: what felt best is relative to this
   task's own rewards, not to what success felt like in practice.
2. **Doing it again.** In evaluation MU first does that episode again: the same motions, from the same start, the hand
   pulled back toward the place it was at each step if it strays (GAIN). A Meta-World episode starts the same way each
   time (its task is held) and its physics is exact, so the same motions bring the same moments back, step for step
   (checked: scripts/check_mw_repeat.py); the pull on the hand is then exactly zero, and only matters in a world that
   starts differently.
3. **If it does not work**, the evaluation episode ends without success (the benchmark's evaluation ends an episode at
   its success, so MU knows): MU does not repeat it again, and acts as before, on what it believes and understood
   (insight, the near-miss search). A repeat that worked is repeated in the episodes after.
"""
from __future__ import annotations

import contextlib
import os

import numpy as np

GAIN = float(os.environ.get("MU_REPEAT_GAIN", "0.5"))   # how strongly the hand is pulled back to its old path (of the
                                                        # stray, per step)
STEP = 0.01                                             # Meta-World: an action of 1 moves the hand this far (m)


class Repeat:
    def __init__(self):
        self.episodes = []        # dict(hand (T, 3), act (T, 4), r (T,), peak, t_peak), one per adaptation episode
        self.order = None         # in evaluation: the options in turn, ("repeat", episode) or ("own", None)
        self.j = 0                # ... the one acted on next
        self.log = []             # (option, success) of each evaluation episode

    @contextlib.contextmanager
    def recording(self, pool, i):
        """Every step world i takes while inside: the hand's place before it, the action, the reward."""
        hand, act, r = [], [], []
        step = pool.step_one; own = pool.__dict__.get("step_one")      # (another recorder's, if any: kept)

        def rec(i_, a):
            if i_ == i:
                hand.append(np.asarray(pool._last[i][0][0, 0:3], float).copy())   # (the hand before the step)
            out = step(i_, a)
            if i_ == i:
                act.append(np.asarray(a, np.float32).copy()); r.append(float(out[1]))
            return out
        pool.step_one = rec
        try:
            yield
        finally:
            if own is not None:
                pool.step_one = own                                 # (back as it was)
            else:
                del pool.step_one
            if r:
                R = np.array(r)
                self.episodes.append(dict(hand=np.stack(hand), act=np.stack(act), r=R, peak=float(R.max()),
                                          t_peak=int(R.argmax())))

    def choose(self):
        """The option for this evaluation episode: ("repeat", episode) or ("own", None); None when nothing was kept."""
        if not self.episodes:
            return None
        if self.order is None:
            best = max(self.episodes, key=lambda e: (e["peak"], -e["t_peak"]))
            self.order = [("repeat", best), ("own", None)]
        return self.order[min(self.j, len(self.order) - 1)]

    def done(self, success):
        """How the option acted on went: one that worked is acted on again, one that did not is not."""
        opt = self.order[min(self.j, len(self.order) - 1)] if self.order else ("own", None)
        self.log.append((opt[0], bool(success)))
        if not success and self.j < len(self.order) - 1:
            self.j += 1

    def replay(self, pool, i, ep, budget=500, watch=None):
        """The episode done again. Returns what MWMind.live returns that its callers use."""
        u = pool.envs[i].unwrapped; won, first, t = False, -1, 0
        O = pool._last[i][0]
        for t_ in range(min(budget, len(ep["act"]))):
            a = ep["act"][t_].copy()
            if GAIN:
                a[:3] = np.clip(a[:3] + GAIN * (ep["hand"][t_] - O[0, 0:3]) / STEP, -1.0, 1.0)
            O, R, done, info, S = pool.step_one(i, a); t += 1
            if watch is not None:
                watch(u, dict(t=t, verb="again", analog="what felt best", tries=1, won=won, graph=None))
            if info["success"] > 0:
                won, first = True, t
                break
        return dict(success=won, first=first, steps=t, tried=["again"], target=None, who=None, goal=None, graph="",
                    scene=None, imagined=0, placed=0, analog="what felt best", way=None, felt=False)
