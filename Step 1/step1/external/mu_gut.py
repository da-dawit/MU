"""The gut feeling, and the two minds teaching each other (math/19 §1, §2.6–2.7; ADR-E59). MU is Dawit Chun's idea.

  mind = GutThinker(wm, hand, memory, E, stories=stories, gut=Gut()); mind.reset(ob); ...; mind.finish(ob)
  mind.n_fast, mind.n_slow        # decisions the gut took alone, and those thought through in imagination

**The gut** is felt instances: (where an option lies in the felt space, how it felt, how much it counts).
- An option's gut value is the kernel-weighted valence of the instances near it.
- Its confidence is how much felt experience lies near (the kernel's mass) and how well that experience agrees.
- It costs almost nothing: retrieval, not imagination. Instance retrieval is how practice becomes automatic (Logan
  1988), and how experts decide by recognition (Klein 1998).

**Where it gets its feelings:**
- every real attempt's outcome, at full weight (one bad outcome is enough to feel bad about options like it: a
  somatic marker, Bechara et al. 1997);
- every verdict of slow thinking, at a smaller weight. Imagination's conclusions about each candidate become felt
  instances, so what was deliberate becomes intuitive (thinking fast and slow by distillation: Anthony, Tian & Barber
  2017; here the slow process is MU's own imagination and analogy).

**Emotion decides which mind acts** (uncertainty-based arbitration: Daw, Niv & Dayan 2005). The gut acts alone when
three things hold:
- it is sure: enough felt experience near the best option, and that experience agrees;
- the feeling is calm: no slip, drop or stall in this attempt;
- the threshold that emotion's think act sets is met.
Otherwise MU thinks in imagination. A surprise always sends it back to slow thought.

The felt space is a fixed scaling of the option's grip and its target's felt kind for now. Learning it from what
thinking maps together (the relational shift, F2) comes next.
"""
from __future__ import annotations

import math

import numpy as np

from step1.external import cw_think as TK
from step1.external.mu_mind import StoryThinker, MARK


def features(cand, sub, size, graph=None, block=None):
    """Where an option lies in the felt space: its grip (height, squeeze, rate), the size of what it grips, and that
    thing's felt kind (free or not, liftable or not, supported) and whether the goal places it or holds it."""
    f = [float(np.mean(cand["hfrac"])) / 0.15, float(cand["depth"]) / 0.004, float(cand["rate"]) / 0.002]
    f += list(np.log(np.maximum(np.asarray(size, float), 1e-3)) / math.log(1.5))
    kind = [0.0, 0.0, 0.0, 0.0]
    if graph is not None and block is not None:
        kind = [float(graph.has("free", block)), float(graph.has("liftable", block)),
                float(any(graph.has("supports", x, block) for x in range(graph.n))), 0.0]
    kind[3] = float(bool(sub.get("release", False)))
    return np.asarray(f + [3.0 * k for k in kind], np.float64)       # a felt kind weighs like a large difference


class Gut:
    def __init__(self, bandwidth=1.0, taught=0.3, cap=20000):
        self.X, self.v, self.w = [], [], []
        self.bw, self.taught, self.cap = bandwidth, taught, cap

    def __len__(self):
        return len(self.v)

    def write(self, x, v, w=1.0):
        self.X.append(np.asarray(x, np.float64)); self.v.append(float(v)); self.w.append(float(w))
        if len(self.v) > self.cap:                                    # the oldest, weakest go first
            k = int(np.argmin(self.w[: len(self.w) // 2])); del self.X[k], self.v[k], self.w[k]

    def value(self, X):
        """Gut value (n,), and its confidence: (kernel mass (n,), agreement (n,))."""
        X = np.atleast_2d(np.asarray(X, np.float64))
        if not self.v:
            z = np.zeros(len(X)); return z, z, z
        M = np.stack(self.X); v = np.asarray(self.v); w = np.asarray(self.w)
        d2 = ((X[:, None, :] - M[None]) ** 2).sum(-1)
        k = w[None] * np.exp(-d2 / (2 * self.bw ** 2))
        mass = k.sum(1)
        val = (k * v[None]).sum(1) / np.maximum(mass, 1e-12)
        var = (k * (v[None] - val[:, None]) ** 2).sum(1) / np.maximum(mass, 1e-12)
        agree = 1.0 - np.clip(np.sqrt(var), 0, 1)
        return np.where(mass > 1e-9, val, 0.0), mass, np.where(mass > 1e-9, agree, 0.0)


class GutThinker(StoryThinker):
    """StoryThinker with the gut: options felt at once, the gut acting alone when it is sure and the feeling is calm,
    and slow thought teaching it."""

    def __init__(self, wm, hand, memory, E, gut=None, sure=3.0, agree=0.7, gut_w=0.5, **kw):
        super().__init__(wm, hand, memory, E, **kw)
        self.intuition = gut if gut is not None else Gut()   # (self.gut is MU-3 v8's per-episode grip dict)
        self.sure, self.agree, self.gut_w = sure, agree, gut_w
        self.n_fast = 0; self.n_slow = 0

    def reset(self, ob):
        super().reset(ob)
        self.feat = [None] * self.E                                    # the adopted option's place in the felt space

    def _x(self, w, row):
        s, c = row[1], row[2]
        b = int(s["block"])
        return features(c, s, self._ob["movable"][w, b, 0:3], self.graph[w], b)

    def _story_gut(self, w, s, cand):
        """The story gut (mu_mind) plus the felt instances: options near what felt bad feel bad (pruning, Damasio)."""
        base = super()._story_gut(w, s, cand)
        if not len(self.intuition):
            return base
        v, mass, _ = self.intuition.value(self._x(w, (w, s, cand))[None])
        v, near = float(v[0]), float(min(1.0, mass[0]))
        return base + (MARK * v * near if v < 0 else self.gut_w * v * near)    # bad is stronger than good

    def _calm(self, w):
        a = self.att[w] if self.att[w] is not None else {}
        recent = self.events[w][a.get("ev0", 0):] if a else self.events[w][-3:]
        return self.frustration[w] < 1.0 and not any(e in ("slip", "drop", "stuck", "tilt") for e in recent)

    def _fast_choice(self, ws, rows):
        out = {}
        if not len(self.intuition):
            return out
        for w in np.unique(ws):
            idx = np.flatnonzero(ws == w)
            X = np.stack([self._x(w, rows[i]) for i in idx])
            v, mass, agree = self.intuition.value(X)
            best = int(np.argmax(v + 1e-6 * mass))
            if mass[best] >= self.sure and agree[best] >= self.agree and self._calm(w):
                out[int(w)] = int(idx[best])
        self.n_fast += len(out); self.n_slow += len(np.unique(ws)) - len(out)
        return out

    def _taught(self, ws, rows, score, imagined):
        """What imagination concluded becomes felt, more weakly than what happened."""
        for i in np.flatnonzero(imagined):
            w = int(ws[i]); v = float(np.clip(1.0 - score[i] / 0.1, -1.0, 1.0))
            self.intuition.write(self._x(w, rows[i]), v, self.intuition.taught)

    def _dread(self, ob, w):
        """How bad the usual way feels here: the gut's value at the recalled lifts' own grips (before any variation)."""
        sg = TK.subgoals(ob["movable"][w], ob["goal"][w], ob["fixed"][w])
        if not sg or not len(self.intuition):
            return 0.0
        s = sg[0]; b = int(s["block"]); size = ob["movable"][w, b, 0:3]
        X = []
        for ep in self.memory.recall(size, k=self.n_recall, temperature=self.temperature[w]):
            h = float(np.clip(ep.hfrac[ep.essence()].mean(), 0.2, 0.5))
            X.append(features(dict(hfrac=np.full(3, h), depth=ep.depth, rate=ep.rate), s, size, self.graph[w], b))
        if not X:
            return 0.0
        v, mass, _ = self.intuition.value(np.stack(X))
        felt = v[mass >= 0.5]
        return float(felt.min()) if len(felt) else 0.0

    def _before_think(self, ob, w):
        """When the usual way feels bad, think more broadly (Copycat's temperature, raised by a feeling, not a timer)."""
        if self._dread(ob, w) < -0.3:
            self.temperature[w] = max(self.temperature[w], 0.6); self.events[w].append("dread")

    def think(self, ob, worlds):
        self._ob = ob
        super().think(ob, worlds)
        for w in worlds:
            if self.att[w] is not None and self.chosen[w] is not None:
                self.feat[w] = self._x(w, (w, self.chosen[w]["subgoal"], self.chosen[w]))
                self.att[w]["ev0"] = len(self.events[w])

    def _close(self, ob, w):
        a = self.att[w]
        n0 = len(self.stories)
        super()._close(ob, w)
        if len(self.stories) > n0 and self.feat[w] is not None:      # what really happened, at full weight
            self.intuition.write(self.feat[w], self.stories.stories[-1].valence, 1.0)
        self.feat[w] = None
