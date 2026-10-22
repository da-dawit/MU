"""Insight: MU explains a success it did not understand, by experiment (OBS 5.176, ADR-E70). MU is Dawit Chun's idea.

  ins = Insight(n_obj)                          # one per task, kept with goals from feel (mw_feel.Feel.insight)
  ins.episode_start(reward_felt)                # an episode begins: is it an experiment?
  ins.see(hand, things, start, reward, level)   # every step with the reward felt
  ins.by(dict(who=, verb=, goal=))              # ... and, in a moment that felt like success, the try acting then
  ins.target(things)                            # (who, where) to bring about, or None: goals from feel decide
  ins.verb()                                    # ... and the verb to try first, or None
  ins.episode_end(full)                         # did the success come back? confirm the cause, or test the next

A child who knocks a toy closer with a stick has not learned that sticks bring things closer. It learns when the lucky
success becomes a puzzle and it tries again on purpose: Piaget's "discovery of new means through active
experimentation" (stage 5 of sensorimotor intelligence); Koehler's apes. In the meta-test's adaptation episodes MU
often felt success and could not do it again (stick-push: 8 of 10 goals felt, none reproduced, OBS 5.175), because
goals from feel explain the reward by one thing's place, and the thing MU moved is not always the thing that counts.
Going straight back to the place where it felt like success (MU_REMEMBER, OBS 5.171) fixed stick-push and broke the
hammer and the ring: being there is not always what made it succeed. So an explanation is believed only after it has
made the success come back.

1. **What happened.** The first episode in which the reward feels like what success felt like in practice
   (`felt_success`), MU keeps what it was doing at the first such moment (the thing, the verb, where it aimed), where
   the hand and every thing were in those moments (their middle), which things it had moved since the episode began,
   and which of them it held.
2. **Possible causes**, in order: what MU did (the same try again: a ring carried over its peg lands a few centimetres
   from where it was aimed, so aiming it at where it landed is not the same act); each thing it moved, at its place
   then (first the ones it held, then the others: pushed, knocked, carried by a tool); all of them together; the hand.
3. **Experiments.** Each following episode with the reward tests one cause: MU brings only that about, with its own
   verbs, nothing else, and without touching around first. If the reward feels like success again, the cause is
   confirmed. If it does not, the cause is refuted, or, if MU never managed to bring it about, left untested (the log
   says which). An episode in which experiments on the scene's structure ran first (mw_probe) is no test: they moved
   things (a faucet half turned by them made a try look like the cause, OBS 5.176). Each test is one episode of the
   benchmark's adaptation, counted like any other. A confirmed cause is acted on in the episodes after; if the success
   does not come back, it is doubted again and the next cause tested (a cause must replicate). A success felt after
   every cause was refuted is a new puzzle, explained afresh.
4. **Acting on it.** Once confirmed, MU brings the cause about, also without the reward (evaluation), first by the
   verb that brought the success back (a ring is put over its peg from above, not pushed into it), aimed where it was
   aimed then: a place that worked is kept, not averaged with later successes (averaging moved the ring's aim by a
   centimetre, off its peg). Nothing confirmed, nothing changes: goals from feel decide, as before.
"""
from __future__ import annotations

import os

import numpy as np

MOVED = 0.03          # a thing MU moved: this far from where it was when the episode began (m)
THERE = 0.03          # a thing is at its place in the explanation within this (m)
HOLD = 0.05           # a thing held: the hand within this of it (m), in most moments of the success
DOUBT = os.environ.get("MU_INSIGHT_DOUBT", "1") == "1"   # a confirmed cause that fails to bring the success back is
                                                         # doubted (disappointment); 0: kept whatever happens


class Insight:
    def __init__(self, n_obj):
        self.n = n_obj
        self.snap = None              # dict(things (n, 3), hand (3,), held [k], moved [k], try_): what happened
        self.causes = []              # [("try", None) | ("thing", k) | ("all", None) | ("hand", None)], in order
        self.i = 0                    # the cause tested next
        self.confirmed = None         # the cause that made the success come back
        self.how = None               # ... and the verb that did
        self.testing = False
        self.reward_felt = False
        self.ep = []                  # this episode's moments of felt success: (hand, things, start)
        self.tries = []               # ... and the tries acting in them
        self.brought = False          # the cause under test was brought about in this episode
        self.log = []                 # (cause, came back: True, False, or None when it was never brought about)

    def episode_start(self, reward_felt):
        self.ep, self.tries, self.reward_felt, self.brought = [], [], bool(reward_felt), False
        self.testing = bool(reward_felt and self.snap is not None and self.confirmed is None and
                            self.i < len(self.causes))

    def see(self, hand, things, start, reward, level, felt=None):
        """One step with the reward felt. level: the reward that feels like success (None: not known); felt, when
        given, says whether the moment felt like success (the reward, or what "done" feels like: mw_done)."""
        if self.testing and not self.brought:
            self.brought = self._there(self.causes[self.i], hand, things)
        if (felt if felt is not None else level is not None and reward >= level):
            self.ep.append((np.asarray(hand, float).copy(), np.asarray(things, float).reshape(self.n, 3).copy(),
                            np.asarray(start, float).reshape(self.n, 3)))

    def by(self, t):
        """The try acting in a moment of felt success: dict(who (a thing), verb, goal (where it was aimed))."""
        self.tries.append(dict(who=t["who"], verb=t["verb"], goal=np.asarray(t["goal"], float).copy()))

    def _explain(self):
        """What happened in this episode's felt successes, and the causes to test."""
        H = np.stack([m[0] for m in self.ep]); X = np.stack([m[1] for m in self.ep]); start = self.ep[0][2]
        hand, things = H.mean(0), X.mean(0)
        moved = [k for k in range(self.n) if np.linalg.norm(things[k] - start[k]) > MOVED]
        held = [k for k in moved if np.mean(np.linalg.norm(H - X[:, k], axis=1) < HOLD) > 0.5]
        pushed = sorted((k for k in moved if k not in held), key=lambda k: -np.linalg.norm(things[k] - start[k]))
        self.snap = dict(things=things, hand=hand, held=held, moved=moved, try_=self.tries[0] if self.tries else None)
        self.causes = ([("try", None)] if self.tries else []) + [("thing", k) for k in held + pushed] + \
            ([("all", None)] if len(moved) > 1 else []) + [("hand", None)]

    def _there(self, cause, hand, things):
        """Whether the cause is brought about now (the same try again is, as soon as it is tried)."""
        kind, k = cause; s = self.snap; things = np.asarray(things, float).reshape(self.n, 3)
        if kind == "try":
            return True
        if kind == "thing":
            return bool(np.linalg.norm(things[k] - s["things"][k]) < THERE)
        if kind == "hand":
            return bool(np.linalg.norm(np.asarray(hand, float) - s["hand"]) < THERE)
        return all(np.linalg.norm(things[j] - s["things"][j]) < THERE for j in s["moved"])

    def episode_end(self, clean=True):
        """clean: the episode was a fair test, from the scene as it starts and with the steps to act (False:
        experiments on the scene's structure ran first, moving things and taking steps)."""
        if not self.reward_felt:
            return
        came = bool(self.ep)
        if self.snap is None or (came and self.confirmed is None and not self.testing and self.i >= len(self.causes)):
            if came:                                         # (a success after every cause was refuted: a new
                self._explain(); self.i = 0                  # puzzle)
        elif self.testing and clean:
            cause = self.causes[self.i]
            if came:                                         # it came back: confirmed (also when it came on the
                self.log.append((cause, True)); self.confirmed = cause   # way to bringing it about)
                verbs = [t["verb"] for t in self.tries]
                self.how = max(set(verbs), key=verbs.count) if verbs else None
            else:                                            # refuted, or (never brought about) left untested
                self.log.append((cause, False if self.brought else None)); self.i += 1
        elif DOUBT and self.confirmed is not None and clean and not came:   # acted on, and it did not come back:
            self.log.append((self.confirmed, False)); self.confirmed = self.how = None; self.i += 1   # doubted,
        self.testing, self.ep, self.tries = False, [], []                                 # and the next tested

    def _all(self, things):
        """All moved things at their places, one at a time: the pushed ones first, the held ones last (held at the
        end, as they were)."""
        s = self.snap
        order = [k for k in s["moved"] if k not in s["held"]] + s["held"]
        for k in order:
            if np.linalg.norm(np.asarray(things[k], float) - s["things"][k]) > THERE:
                return k, s["things"][k].copy()
        return order[-1], s["things"][order[-1]].copy()

    def _cause(self):
        return self.causes[self.i] if self.testing else self.confirmed

    def target(self, things):
        """(who, where) to bring about now, or None (goals from feel decide): the cause under test in an experiment,
        else the confirmed one."""
        cause = self._cause()
        if cause is None:
            return None
        kind, k = cause
        if kind == "try":
            return self.snap["try_"]["who"], self.snap["try_"]["goal"].copy()
        if kind == "thing":
            return k, self.snap["things"][k].copy()
        if kind == "hand":
            return "hand", self.snap["hand"].copy()
        return self._all(things)

    def verb(self):
        """The verb to try first: the one that brought the confirmed cause about; in a test of the same try again,
        that try's."""
        if self.confirmed is not None:
            return self.how
        cause = self._cause()
        return self.snap["try_"]["verb"] if cause is not None and cause[0] == "try" else None
