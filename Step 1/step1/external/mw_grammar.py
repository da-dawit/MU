"""The contact grammar on the Sawyer (math/19 §2.4 step 3, ADR-E58): a story's sentence, in role terms, carried out by
the robot's body. MU is Dawit Chun's idea.

  ex = Executor([("grasp", "target"), ("lift", "target"), ("carry", "target"), ("place", "target")], {"target": 0})
  A = ex.act(ob)              # every step: the Sawyer's action (E, 4), from mw_objects' view ob; ex.done, ex.stuck

Every verb is a closed loop ended by a felt event, the phases of human manipulation (Johansson & Flanagan 2009). The
same verbs serve every task; which sentence to say is what analogy decides (mu_story).

| verb | what the hand does | it ends when |
|---|---|---|
| reach_goal | goes to the goal, over what is near | the hand is at the goal |
| grasp X | opens, comes over X, goes down around it, closes | both pads feel X |
| lift X | rises, holding X | X is up by a few centimetres |
| carry X | moves, holding X, so that X goes to the goal | X is at the goal |
| place X | lowers X to the goal's height, opens, rises | it has let go |
| push X | comes to X's far side from the goal, low, and pushes it along the line to the goal | X is at the goal |
| press X | comes to X on the side away from the goal and moves it toward the goal (a button, a lever) | X is at the goal |
| pull X | grasps X (a handle) and draws it toward the goal, the way it gives | X is at the goal |

The goal is the task's goal position. When it is hidden (ML45), it is what MU has felt (mu_gut: goals from feel).

**Two things are felt, not set.**
- *Where a descent stops.* When the hand, told to go down, stops going down, something is under it (the table, the
  thing itself), and a grasp closes there.
- *The hand's floor.* The lowest the hand has been able to go is remembered, and no target is set below it. The hand
  pushes a low thing as low as it can reach, with its fingers spanning the thing.
"""
from __future__ import annotations

import numpy as np

from step1.external.mw_objects import ACTION_SCALE

CLEAR = 0.06          # how high above a thing the hand travels before coming down to it (m)
NEAR = 0.012          # the hand is at a point within this (m)
AT_GOAL = 0.02        # a thing is at its goal within this (m)
LIMIT = 150           # steps a verb may take before it is stuck
GAIN = 0.1            # the share of the remaining way commanded each step: the arm lags its target, so commanding the
                      # whole way overshoots and oscillates (Meta-World's own policies use the same gain, 10 per m)


def _to(h, p, gain=GAIN):
    """The action that moves the hand from h toward p (at most 1 cm of target a step, each way)."""
    return np.clip((p - h) / ACTION_SCALE * gain, -1.0, 1.0)


class Executor:
    def __init__(self, sentence, binding, E=1):
        self.sentence, self.binding, self.E = list(sentence), dict(binding), E
        self.i = np.zeros(E, int); self.t = np.zeros(E, int); self.mode = [None] * E
        self.done = np.zeros(E, bool); self.stuck = np.zeros(E, bool); self.events = [[] for _ in range(E)]
        self.z0 = np.zeros(E); self.pulling = np.zeros(E, bool); self.wants_down = np.zeros(E, bool)
        self.t0 = [None] * E                       # where the thing was when the press began
        self.floor = np.zeros(E)                   # the lowest the hand has been able to go (felt)
        self.last_z = np.full(E, np.nan); self.still = np.zeros(E, int)

    def _obj(self, ob, w, role):
        return ob["movable"][w, self.binding[role]]

    def act(self, ob, S=None):
        """The Sawyer's actions (E, 4) for this step. S: the senses (MWPool's), for touch."""
        E = len(ob["tips"]); A = np.zeros((E, 4), np.float32)
        h = ob["tips"][:, 2]; goal = ob["goal"][:, 0, 3:6]
        mov = ob["movable"]
        for w in range(E):                          # a descent that stops: the hand has met something below
            if not np.isnan(self.last_z[w]) and self.last_z[w] - h[w, 2] < 0.0003 and self.wants_down[w]:
                self.still[w] += 1
                under = (np.linalg.norm(mov[w, :, 3:5] - h[w, 0:2], axis=-1) < mov[w, :, 0] / 2 + 0.03).any() \
                    if mov.shape[1] else False
                if self.still[w] >= 4 and not under and self.floor[w] == 0.0:  # nothing under it: the table, felt
                    self.floor[w] = h[w, 2] - 0.002                                # once (it does not move)
            else:
                self.still[w] = 0
        self.last_z = h[:, 2].copy(); self.wants_down = np.zeros(E, bool)
        for w in range(E):
            if self.done[w] or self.stuck[w]:
                A[w, 3] = -1.0 if self.done[w] else 0.0
                continue
            verb, *roles = self.sentence[self.i[w]]
            a, end = getattr(self, "_" + verb)(ob, S, w, h[w], goal[w], *roles)
            if a[2] < -0.05:                                    # it means to go down (however gently)
                self.wants_down[w] = True
            A[w] = a; self.t[w] += 1
            if end:
                self.events[w].append(f"{verb} done"); self.i[w] += 1; self.t[w] = 0; self.mode[w] = None
                self.pulling[w] = False; self.t0[w] = None
                if self.i[w] >= len(self.sentence):
                    self.done[w] = True
            elif self.t[w] > LIMIT:
                self.stuck[w] = True; self.events[w].append(f"{verb} stuck")
        return A

    def _touch(self, S, w, role):
        k = self.binding[role]
        return S is not None and S["touch_obj"][w, 0, k] > 0.05 and S["touch_obj"][w, 1, k] > 0.05

    # ---------------------------------------------------------------- the verbs
    def _reach_goal(self, ob, S, w, h, goal):
        a = np.zeros(4, np.float32); a[0:3] = _to(h, goal); a[3] = -1.0
        return a, np.linalg.norm(goal - h) < NEAR

    def _grasp(self, ob, S, w, h, goal, role):
        x = self._obj(ob, w, role); p = x[3:6]; a = np.zeros(4, np.float32)
        above = p + np.array([0, 0, CLEAR])
        m = self.mode[w] or "over"
        if m == "over":
            a[0:3] = _to(h, above); a[3] = -1.0
            if np.linalg.norm(h[0:2] - p[0:2]) < NEAR and abs(h[2] - above[2]) < 0.03:
                m = "down"
        if m == "down":
            low = p + np.array([0, 0, 0.005])
            a[0:3] = _to(h, low); a[3] = -1.0
            if h[2] - low[2] < 0.01 or self.still[w] >= 4:                 # there, or it stopped going down
                m = "close"
        if m == "close":
            a[0:3] = _to(h, p + np.array([0, 0, 0.005])); a[3] = 1.0
            self.mode[w] = m
            return a, self._touch(S, w, role) and ob["grip"][w] < 0.85
        self.mode[w] = m
        return a, False

    def _lift(self, ob, S, w, h, goal, role):
        x = self._obj(ob, w, role); a = np.zeros(4, np.float32)
        if self.t[w] == 0:
            self.z0[w] = x[5]
        a[2] = 1.0; a[3] = 1.0
        return a, x[5] - self.z0[w] > 0.04

    def _carry(self, ob, S, w, h, goal, role):
        x = self._obj(ob, w, role); a = np.zeros(4, np.float32)
        a[0:3] = _to(h, h + (goal - x[3:6])); a[3] = 1.0                  # move the hand as the thing must move
        return a, np.linalg.norm(goal - x[3:6]) < AT_GOAL

    def _place(self, ob, S, w, h, goal, role):
        a = np.zeros(4, np.float32); m = self.mode[w] or "open"
        if m == "open":
            a[3] = -1.0
            if ob["grip"][w] > 0.9:
                m = "up"
        if m == "up":
            a[2] = 1.0; a[3] = -1.0
        self.mode[w] = m
        return a, m == "up" and self.t[w] > 10

    def _behind(self, x, goal, back, w):
        d = goal[0:2] - x[3:5]; n = np.linalg.norm(d)
        d = d / n if n > 1e-6 else np.array([0.0, 1.0])
        return np.array([*(x[3:5] - d * back), max(x[5], self.floor[w] + 0.002)]), d

    def _push(self, ob, S, w, h, goal, role):
        x = self._obj(ob, w, role); a = np.zeros(4, np.float32); a[3] = 1.0      # a closed hand pushes
        spot, d = self._behind(x, goal, back=x[0] / 2 + 0.035, w=w)
        m = self.mode[w] or "around"
        if m == "around":                                       # come round, high, to the far side, then down
            hi = spot + np.array([0, 0, CLEAR])
            a[0:3] = _to(h, hi if np.linalg.norm(h[0:2] - spot[0:2]) > NEAR else spot)
            if np.linalg.norm(h[0:2] - spot[0:2]) < 0.015 and (abs(h[2] - spot[2]) < 0.015 or self.still[w] >= 4):
                m = "push"
        if m == "push":                                         # along the line to the goal, staying behind it
            target = x[3:6] + np.array([*(d * 0.02), 0.0]) - np.array([*(d * (x[0] / 2 + 0.02)), 0.0])
            a[0:3] = _to(h, np.array([target[0], target[1], spot[2]]))
            if np.linalg.norm((h[0:2] - x[3:5]) - (-d) * (x[0] / 2 + 0.02)) > 0.04:   # it slid off the line: again
                m = "around"
        self.mode[w] = m
        return a, np.linalg.norm(goal - x[3:6]) < AT_GOAL

    def _via(self, h, p, over):
        """Toward p, first over it at height `over` if the hand is not yet above it."""
        if np.linalg.norm(h[0:2] - p[0:2]) > NEAR and h[2] < over - 0.01:
            return _to(h, np.array([h[0], h[1], over]))
        if np.linalg.norm(h[0:2] - p[0:2]) > NEAR:
            return _to(h, np.array([p[0], p[1], over]))
        return _to(h, p)

    def _press(self, ob, S, w, h, goal, role):
        x = self._obj(ob, w, role); a = np.zeros(4, np.float32); a[3] = 1.0
        d = goal - x[3:6]; n = np.linalg.norm(d); d = d / max(n, 1e-6)
        start = x[3:6] - d * 0.03                               # on the side away from where it must go
        m = self.mode[w] or "come"
        if m == "come":
            a[0:3] = self._via(h, start, max(start[2], x[5]) + CLEAR)
            if np.linalg.norm(h - start) < 0.015:
                m = "press"
        if m == "press":
            if self.t0[w] is None:
                self.t0[w] = x[3:6].copy()
            moved = x[3:6] - self.t0[w]
            if np.linalg.norm(moved) > 0.005 and float(moved @ d) > 0:      # it gives this way: push the way it gives
                d = moved / np.linalg.norm(moved)
            a[0:3] = _to(h, x[3:6] + d * 0.03)
        self.mode[w] = m
        return a, n < AT_GOAL

    def _pull(self, ob, S, w, h, goal, role):
        if not self.pulling[w]:                                 # first grasp it
            a, got = self._grasp(ob, S, w, h, goal, role)
            if got:
                self.pulling[w] = True
            return a, False
        x = self._obj(ob, w, role); a = np.zeros(4, np.float32); a[3] = 1.0
        a[0:3] = _to(h, h + (goal - x[3:6]))                    # then draw it as it must go
        return a, np.linalg.norm(goal - x[3:6]) < AT_GOAL
