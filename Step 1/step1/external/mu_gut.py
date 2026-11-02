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
        self._stack = None

    def __getstate__(self):
        d = dict(self.__dict__); d.pop("_stack", None)              # (saved and copied without the cache)
        return d

    def _arrays(self):
        """The instances as arrays, kept until the next write (the same numbers, without re-stacking every call)."""
        st = getattr(self, "_stack", None)
        if st is None or len(st[1]) != len(self.v):
            st = self._stack = (np.stack(self.X), np.asarray(self.v), np.asarray(self.w))
        return st

    def value(self, X):
        """Gut value (n,), and its confidence: (kernel mass (n,), agreement (n,))."""
        X = np.atleast_2d(np.asarray(X, np.float64))
        if not self.v:
            z = np.zeros(len(X)); return z, z, z
        M, v, w = self._arrays()
        d2 = ((X[:, None, :] - M[None]) ** 2).sum(-1)
        k = w[None] * np.exp(-d2 / (2 * self.bw ** 2))
        mass = k.sum(1)
        val = (k * v[None]).sum(1) / np.maximum(mass, 1e-12)
        var = (k * (v[None] - val[:, None]) ** 2).sum(1) / np.maximum(mass, 1e-12)
        agree = 1.0 - np.clip(np.sqrt(var), 0, 1)
        return np.where(mass > 1e-9, val, 0.0), mass, np.where(mass > 1e-9, agree, 0.0)


TROUBLE = ("slip", "drop", "stuck", "tilt", "dread")
COPE = __import__("os").environ.get("MU_COPE", "1") == "1"   # OBS 5.254, a lesion: 0, no predicament's way
                       # out is taken (no firmer grip recalled after a slip or drop, none at the next thought)


class Predicaments:
    """Remembered ways out (relief tagging; math/19 §2.6–2.7). Under each felt predicament, the change of approach that
    ended it, written as strongly as the trouble was deep and the relief large. A strong later event consolidates what
    came just before it: synaptic tagging (Frey & Morris 1997), behavioural tagging (Moncada & Viola 2007)."""

    def __init__(self, bandwidth=1.0):
        self.key, self.change, self.w, self.bw = [], [], [], bandwidth

    def __len__(self):
        return len(self.w)

    def write(self, key, change, weight):
        self.key.append(np.asarray(key, np.float64)); self.change.append(np.asarray(change, np.float64))
        self.w.append(float(weight))

    def recall(self, key):
        """The remembered change for a predicament like this one, and how much experience backs it."""
        if not self.w:
            return None, 0.0
        k = np.exp(-((np.stack(self.key) - np.asarray(key)[None]) ** 2).sum(-1) / (2 * self.bw ** 2)) * np.asarray(self.w)
        if k.sum() < 1e-9:
            return None, 0.0
        return (k[:, None] * np.stack(self.change)).sum(0) / k.sum(), float(k.sum())


def predicament(events, max_phase, progress, graph=None, block=None):
    """Where an attempt's trouble lies in the felt space of predicaments: what went wrong and how often (capped), how far
    it got, how much nearer the goal it came, and the felt kind of what it held. No object's identity enters, so the
    same trouble with a different thing is the same predicament."""
    f = [min(events.count(e), 3) / 3 * 3.0 for e in TROUBLE] + [max_phase / 6 * 2.0, float(np.clip(progress, -1, 1))]
    if graph is not None and block is not None:
        f += [float(graph.has("free", block)), float(graph.has("liftable", block))]
    else:
        f += [0.0, 0.0]
    return np.asarray(f, np.float64)


class GutThinker(StoryThinker):
    """StoryThinker with the gut: options felt at once, the gut acting alone when it is sure and the feeling is calm,
    and slow thought teaching it. With predicament memory and relief tagging (math/19 §2.6–2.7): when a change of
    approach ends a run of trouble, the change is remembered under the trouble, and the next time that trouble comes,
    with whatever object, the change is made at once."""

    def __init__(self, wm, hand, memory, E, gut=None, sure=3.0, agree=0.7, gut_w=0.5, predicaments=None, **kw):
        super().__init__(wm, hand, memory, E, **kw)
        self.intuition = gut if gut is not None else Gut()   # (self.gut is MU-3 v8's per-episode grip dict)
        self.predicaments = predicaments                      # a Gut over predicaments; values are remembered changes
        self.sure, self.agree, self.gut_w = sure, agree, gut_w
        self.n_fast = 0; self.n_slow = 0

    def reset(self, ob):
        super().reset(ob)
        self.feat = [None] * self.E                                    # the adopted option's place in the felt space
        self.trouble = [None] * self.E                                 # the run of trouble since the last success
        self.bias = [(0.0, 0.0)] * self.E                              # the remembered way out, for the next thought
        self.n_cope = 0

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

    def act(self, ob):
        """At the moment of trouble, a predicament felt before is recognized and its way out taken at once ("this
        again: I know what to do"), not after frustration's timer."""
        out = super().act(ob)
        if not COPE or self.predicaments is None or not len(self.predicaments) or self.plan is None:
            return out
        for w in range(self.E):
            a = self.att[w]
            if a is None or "depth0" not in a or a.get("coped"):
                continue
            ev = self.events[w][a.get("ev0", 0):]
            if not any(e in ("slip", "drop") for e in ev):
                continue
            key = predicament(ev, max(a["phases"]) if a["phases"] else 0, 0.0, a["graph"], a["block"])
            change, mass = self.predicaments.recall(key)
            if change is not None and mass >= 0.5:
                d = min(a["depth0"] + float(change[0]), 0.03)
                self.plan.depth[w] = max(float(self.plan.depth[w]), d)
                kb = (w, a["block"]); self.felt_depth[kb] = max(self.felt_depth.get(kb, 0.0), d)
                a["coped"] = True; self.events[w].append("cope"); self.n_cope += 1
        return out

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
        for ep in self.memory.recall(size, k=self.n_recall, temperature=self.temperature[w], task=getattr(self, "task", None)):
            h = float(np.clip(ep.hfrac[ep.essence()].mean(), 0.2, 0.5))
            X.append(features(dict(hfrac=np.full(3, h), depth=ep.depth, rate=ep.rate), s, size, self.graph[w], b))
        if not X:
            return 0.0
        v, mass, _ = self.intuition.value(np.stack(X))
        felt = v[mass >= 0.5]
        return float(felt.min()) if len(felt) else 0.0

    def _before_think(self, ob, w):
        """When the usual way feels bad, think more broadly (Copycat's temperature, raised by a feeling, not a timer).
        In a predicament felt before, make at once the change that ended it then."""
        if self._dread(ob, w) < -0.3:
            self.temperature[w] = max(self.temperature[w], 0.6); self.events[w].append("dread")
        tr = self.trouble[w]
        if not COPE or tr is None or self.predicaments is None or not len(self.predicaments):
            return
        change, mass = self.predicaments.recall(tr["key"])                  # what ended it, on average
        if change is None or mass < 0.5:
            return
        self.bias[w] = (float(change[1]) if len(change) > 1 else 0.0, float(change[0]))   # grip as the way out
                                                                                    # was: higher, firmer
        self.events[w].append("cope"); self.n_cope += 1

    def _grip_bias(self, w):
        return self.bias[w]

    def think(self, ob, worlds):
        self._ob = ob
        super().think(ob, worlds)
        for w in worlds:
            self.bias[w] = (0.0, 0.0)
            if self.att[w] is not None and self.chosen[w] is not None:
                self.feat[w] = self._x(w, (w, self.chosen[w]["subgoal"], self.chosen[w]))
                self.att[w]["ev0"] = len(self.events[w]); self.att[w]["depth0"] = float(self.plan.depth[w])

    def _close(self, ob, w):
        a = self.att[w]
        n0 = len(self.stories)
        start_depth = a["depth0"] if a is not None and "depth0" in a else None
        super()._close(ob, w)
        if len(self.stories) > n0 and self.feat[w] is not None:      # what really happened, at full weight
            self.intuition.write(self.feat[w], self.stories.stories[-1].valence, 1.0)
        self.feat[w] = None
        if len(self.stories) == n0 or a is None:
            return
        st = self.stories.stories[-1]; ev = self.events[w][a.get("ev0", 0):]
        if st.valence >= 0.3:                                          # relief: the trouble before it is over
            tr = self.trouble[w]
            if tr is not None and self.predicaments is not None and start_depth is not None:
                wgt = (st.valence - tr["valence"]) * (1 + tr["n"])     # as strongly as the trouble was deep
                self.predicaments.write(tr["key"], [start_depth - tr["depth"], a["hfrac"] - tr["hfrac"]], wgt)
            self.trouble[w] = None
        elif any(e in TROUBLE for e in ev):                            # trouble: remember how it began
            if self.trouble[w] is None:
                self.trouble[w] = dict(key=predicament(ev, max(a["phases"]) if a["phases"] else 0, 0.0,
                                                       a["graph"], a["block"]),
                                       depth=start_depth if start_depth is not None else 0.0, hfrac=a["hfrac"],
                                       valence=st.valence, n=1)
            else:
                self.trouble[w]["n"] += 1
