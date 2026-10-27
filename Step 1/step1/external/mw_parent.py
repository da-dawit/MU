"""The parent on the Sawyer: a grown MU answers the child's call while the child practises (math/19 §2.8, ADR-E70;
mu_parent for CausalWorld). MU is Dawit Chun's idea.

  parent = MWParent(grown_memory, grown_gut)           # a grown MU: its stories and its gut
  MM.practice(child, tasks, parent=parent)             # the child calls when an episode did not feel like success

1. **The call.** The child practises a training task with the goal hidden. When an episode ends without the reward
   having felt like success (what success felt like is learned in practice: `felt_success`), it calls.
2. **Showing.** The first time it calls in a task, the parent's good stories of that task are written into the child's
   memory, at the child's trust: a demonstration is a story in another body, mapped by the same structure mapping as the
   child's own memories ("like me", Meltzoff 2007).
3. **Referencing.** Each time it calls, the parent's felt instances about situations like the child's (near in the
   gut's felt space, for every approach the child could take) are written into the child's gut at the child's trust:
   the child avoids what went badly for the parent before failing itself (social referencing: Sorce et al. 1985;
   vicarious fear learning: Olsson & Phelps 2007).
4. **Showing how** (with learned motor skills, mw_motor). Each time the child calls, the parent's felt ways of doing
   each verb on things like the child's (near in the motor gut's situation: what the thing is, its shape, the way)
   are written into the child's motor gut at the child's trust: how the parent takes hold of such a thing, and what
   went wrong for it, before the child has found out alone (OBS 5.190).
5. **Alone at test time.** The parent teaches training tasks only; on the benchmark's test tasks the child is alone, as
   the protocol requires. A grown child can be the next parent (generations).
"""
from __future__ import annotations

import copy
import os

import numpy as np

from step1.external import mu_story as MS


REFER = os.environ.get("MU_PARENT_REFER", "1") == "1"   # the parent also shares its felt instances (its fears and
                                                       # likings); 0: it only shows its good stories (OBS 5.179)
RATCHET = os.environ.get("MU_RATCHET", "0") == "1"     # the parent passes on all it holds as its own (OBS 5.217):
                                                       # a story or a felt instance it was taught reaches its child at
                                                       # the child's trust once, not at that trust again for every
                                                       # generation before (high-fidelity transmission, the ratchet of
                                                       # culture: Tennie, Call & Tomasello 2009). 0: each generation
                                                       # discounts it again (0.8, then 0.64, 0.51, ...)


class MWParent:
    def __init__(self, memory, gut, trust=0.8, near=0.3, motor=None):
        self.memory, self.gut, self.trust, self.near = memory, gut, trust, near
        self.motor = motor                      # the parent's motor gut (mw_motor), with learned motor skills
        self.shown, self.calls, self.referred, self.shown_how = set(), 0, 0, 0

    @staticmethod
    def _task_of(st):
        return st.source.split(" world ")[0].replace("the parent: ", "")

    def show(self, child_memory, task, good=0.3):
        """The parent's good stories of `task`, written into the child's memory as the parent's, at the child's trust
        (once per task). Returns how many were shown."""
        if task in self.shown:
            return 0
        self.shown.add(task); n = 0
        for st in self.memory.stories:
            if st.valence < good or self._task_of(st) != task:
                continue
            c = copy.deepcopy(st)
            c.source = f"the parent: {st.source}"
            c.strength = (1.0 if RATCHET else getattr(st, "strength", 1.0)) * self.trust
            child_memory.write(c); n += 1
        return n

    def refer(self, child_gut, situations):
        """Social referencing: for each felt situation of the child (rows of the gut's felt space), the parent's felt
        instances near it (kernel weight above `near`) are written into the child's gut at the child's trust. Returns
        how many were shared."""
        if not self.gut.v or not len(situations):
            return 0
        M = np.stack(self.gut.X); X = np.atleast_2d(np.asarray(situations, float))
        d2 = ((M[:, None, :] - X[None]) ** 2).sum(-1).min(1)
        k = np.exp(-d2 / (2 * self.gut.bw ** 2)); n = 0
        from step1.external.mu_mind import MARK
        for j in np.flatnonzero(k > self.near):
            w = self.gut.w[j]
            if RATCHET:                                  # as the parent's own: a bad feeling at MARK, a good one at 1
                w = MARK if w > 1.0 + 1e-9 else 1.0      # (own weights are 1 or MARK, each generation's trust a factor)
            child_gut.write(self.gut.X[j], self.gut.v[j], w * self.trust); n += 1
        self.referred += n
        return n

    def show_how(self, child, g, k, w):
        """Showing how: the parent's felt ways of doing each verb on things like the child's thing k (near in the motor
        gut's situation), written into the child's motor gut at the child's trust. Returns how many were shared."""
        if self.motor is None or child.motor is None or not self.motor.tried:
            return 0
        from step1.external.mw_motor import BANDWIDTH
        n = 0
        for verb in ("press", "carry", "carry_over"):
            x = child.motor_x(g, k, w, verb)
            for xs, vb, th, v in self.motor.tried:
                if vb == verb and len(xs) == len(x) and \
                        np.exp(-float(((xs - x) ** 2).sum()) / (2 * BANDWIDTH ** 2)) > self.near:
                    child.motor.feel(xs, vb, th, v, self.trust); n += 1
        self.shown_how += n
        return n

    def answer(self, child, task, out):
        """The child called after an episode of `task` (live()'s result `out`): show, show how, then refer."""
        from step1.external import mw_mind as MM
        self.calls += 1
        n = self.show(child.memory, task)
        g, k, w = out.get("scene"), out.get("target"), out.get("way")
        if g is None or k is None or w is None:
            return n, 0
        if isinstance(k, (int, np.integer)):
            self.show_how(child, g, int(k), w)
        if not REFER:
            return n, 0
        X = [MM.felt(g, k, w, v, fr) for v in MM.VERBS for fr in (True, False)]
        return n, self.refer(child.gut, X)
