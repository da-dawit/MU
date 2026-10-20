"""The parent: where feeling and isomorphic thinking meet another mind (math/19 §2.8, ADR-E60). MU is Dawit Chun's idea.

  parent = Parent(grown)                                   # a grown MU (a GutThinker): its own stories, its own gut
  parent.show(child.stories, tasks={"picking"})            # its good stories of training tasks become the child's
  parent.refer(child, ob, w)                               # its feelings about this kind of situation, into the child's gut

1. **A demonstration is a story in another body.** The parent's stories are written in roles (what it did to the
   target, with the tool, on the support) and in body-relative feel (where on the face it gripped, how deep it
   squeezed, how heavy the thing felt). So the child maps them with the same structure mapping as its own memories,
   "like me" (Meltzoff 2007). They are written into the child's memory as strongly as the child trusts the parent.
2. **Social referencing.** When the child looks to the parent (its call), the parent's felt instances about situations
   like the child's are written into the child's gut, at the parent's trust. The child avoids what went badly for the
   parent before failing itself: vicarious somatic markers (social learning of fear: Olsson & Phelps 2007; the visual
   cliff: Sorce et al. 1985).
3. **Scaffolding and weaning.** The parent helps when the child's predicament asks for it (stuck, slipping), and less as
   the child grows (Wood, Bruner & Ross 1976; MU v4's care costs rising with age).
4. **Generations.** A grown child becomes the next parent (`Parent(child)`): its stories and its gut pass on, the
   cultural ratchet (Tomasello 1999).

**Fairness on the standard benchmarks.** `show` and `refer` take the tasks the parent may teach. Test tasks are never
among them, so ML45's five stay unseen.
"""
from __future__ import annotations

import copy

import numpy as np

from step1.external import mu_story as MS
from step1.external.mu_gut import features

SCENE = slice(6, None)           # the part of a felt instance that describes the situation, not the option


class Parent:
    def __init__(self, mind, trust=0.8, age_scale=1500.0):
        self.mind, self.trust, self.age_scale = mind, trust, age_scale

    def _task_of(self, st):
        return st.source.split(" world ")[0].replace("the parent: ", "")

    def show(self, child_stories, tasks, good=0.3):
        """The parent's good stories of `tasks` (training tasks only), written into the child's memory as the parent's,
        at the child's trust. Returns how many were shown."""
        n = 0
        for st in self.mind.stories.stories:
            if st.valence < good or self._task_of(st) not in tasks:
                continue
            c = copy.deepcopy(st)
            c.source = f"the parent: {st.source}"; c.strength = st.strength * self.trust
            child_stories.write(c); n += 1
        return n

    def refer(self, child, ob, w, tasks=None, radius=1.0):
        """Social referencing: the parent's felt instances about situations like the child's now (the same kind of
        thing, of like size), written into the child's gut at the parent's trust. Returns how many were shared."""
        gut = self.mind.intuition
        if not len(gut):
            return 0
        from step1.external import cw_think as TK
        sg = TK.subgoals(ob["movable"][w], ob["goal"][w], ob["fixed"][w])
        if not sg:
            return 0
        s = sg[0]; b = int(s["block"])
        graph = child.graph[w] if getattr(child, "graph", None) is not None and child.graph[w] is not None else \
            child._see(ob, w)
        here = features(dict(hfrac=np.zeros(3), depth=0.0, rate=0.0), s, ob["movable"][w, b, 0:3], graph, b)[SCENE]
        n = 0
        for x, v, wt in zip(gut.X, gut.v, gut.w):
            if np.linalg.norm(x[SCENE] - here) <= radius:
                child.intuition.write(x, v, wt * self.trust); n += 1
        return n

    def helps(self, predicament_n, age, rng):
        """Whether the parent answers now: more when the child is in trouble, less as it grows (weaning)."""
        need = min(1.0, 0.3 + 0.35 * predicament_n)
        return bool(rng.uniform() < need * np.exp(-age / self.age_scale))
