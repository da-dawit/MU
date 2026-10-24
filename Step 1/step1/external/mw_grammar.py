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
| carry_over X | carries X up until it is clear over the goal, across, and down onto it (when the goal rests on something, sets it down until it rests) | X is at the goal, or rests there |
| carry_around X | carries X to a point beside what is in the way (imagined: mw_probe.detour), then to the goal | X is at the goal |
| place X | lowers X to the goal's height, opens, rises | it has let go |
| push X | comes to X's far side from the goal, low, and pushes it along the line to the goal | X is at the goal |
| press X | comes to X on the side away from the goal (from below when it must go up), or on a chosen side (`side`: what MU learned works here), and moves it toward the goal (a button, a lever) | X is at the goal |
| pull X | grasps X (a handle) and draws it toward the goal, the way it gives | X is at the goal |

The goal is the task's goal position. When it is hidden (ML45), it is what MU has felt (mu_gut: goals from feel).
A verb that holds its thing (lift, carry, carry_over, pull while drawing) is stuck the moment the thing is no
longer felt in the hand: it was dropped, or knocked out by something in the way. A verb moving its thing is stuck when
the thing has not given for a moment ("it won't go"), so a blocked way is felt at once, not after the verb's time.
A verb still coming to its thing is stuck if the coming pushed the thing away from the goal ("I am making it worse":
a lever pressed down by a hand coming over it to grasp).

**Two things are felt, not set.**
- *Where a descent stops.* When the hand, told to go down, stops going down, something is under it (the table, the
  thing itself), and a grasp closes there.
- *The hand's floor.* The lowest the hand has been able to go is remembered, and no target is set below it. The hand
  pushes a low thing as low as it can reach, with its fingers spanning the thing.
"""
from __future__ import annotations

import os

import numpy as np

from step1.external.mw_objects import ACTION_SCALE

CLEAR = 0.06          # how high above a thing the hand travels before coming down to it (m)
NEAR = 0.012          # the hand is at a point within this (m)
AT_GOAL = 0.02        # a thing is at its goal within this (m)
LIMIT = 150           # steps a verb may take before it is stuck
LOST = 5              # steps a held thing may go unfelt before it is dropped
STALL = 30            # steps a thing may stay put while the verb moves it before it is stuck ("it won't go")
GIVE = 0.005          # a thing has moved when it has gone this far (m)
BUMP = 0.03           # coming to a thing pushed it this much farther from the goal: the approach makes it worse
UP = 0.3              # a press whose way rises more than this comes at the thing from below (a lever lifted)
STANDOFF = 0.045      # a press from a chosen side starts this far from the thing's point, on that side (m)
REGRASP = os.environ.get("MU_REGRASP", "0") == "1"   # a held thing that slips from the hand is taken hold of again
FELT_DESCENT = os.environ.get("MU_FELT_DESCENT", "0") == "1"   # a learned grasp goes on down past its learned point
                                                    # until the hand is felt to stop (on the thing, or below it), as a
                                                    # hand lowered for a cup goes on until it meets it (OBS 5.209)
DEEPER = 0.05         # ... at most this far below the learned point (m)
REGRASPS = 2          # ... at most this many times in one try
SET = 0.05            # set down, a thing is lowered toward this far below the goal's point, until it rests (m)
SETTLED = 8           # ... and it rests when it has not gone 2 mm lower in this many steps
HOLDS = ("lift", "carry", "carry_over", "carry_around")   # verbs that hold their thing (and pull, once it draws)
GAIN = 0.1            # the share of the remaining way commanded each step: the arm lags its target, so commanding the
                      # whole way overshoots and oscillates (Meta-World's own policies use the same gain, 10 per m)


def _to(h, p, gain=GAIN):
    """The action that moves the hand from h toward p (at most 1 cm of target a step, each way)."""
    return np.clip((p - h) / ACTION_SCALE * gain, -1.0, 1.0)


class Executor:
    def __init__(self, sentence, binding, E=1, rests=False, via=None, side=None, theta=None, frame=None, over_z=None):
        """rests: the goal rests on something (MU imagined it: mw_probe.goal_relations), so a thing carried over is set
        down there until it is felt to rest, not held where the goal's point is. via: the point a thing carried around
        passes on its way (mw_probe.detour). theta: how to do the verbs, learned in play (mw_motor; None: as designed),
        with frame (3, 3): the body's directions at the thing (toward the arm's root, to its side, up)."""
        self.sentence, self.binding, self.E, self.rests = list(sentence), dict(binding), E, rests
        self.theta = theta
        self.F = None if frame is None else np.asarray(frame, float)
        self.over_z = over_z        # carried over, a thing goes at least this high (what MU sees in its way: mw_see)
        self.held_at = [None] * E   # where a felt descent stopped (the grasp closes there)
        self.via = None if via is None else np.asarray(via, float)
        self.side = None if side is None else np.asarray(side, float)   # press: the side the hand comes from (unit)
        self.zs = [[] for _ in range(E)]           # a thing's last heights while it is set down
        self.i = np.zeros(E, int); self.t = np.zeros(E, int); self.mode = [None] * E
        self.done = np.zeros(E, bool); self.stuck = np.zeros(E, bool); self.events = [[] for _ in range(E)]
        self.z0 = np.zeros(E); self.pulling = np.zeros(E, bool); self.wants_down = np.zeros(E, bool)
        self.t0 = [None] * E                       # where the thing was when the press began
        self.trail = [[] for _ in range(E)]        # where it has been over the last few steps of the press
        self.floor = np.zeros(E)                   # the lowest the hand has been able to go (felt)
        self.last_z = np.full(E, np.nan); self.still = np.zeros(E, int)
        self.lost = np.zeros(E, int)                # steps the held thing has gone unfelt
        self.regrasps = np.zeros(E, int)           # times the thing slipped from the hand and was taken hold of again
        self.anchor = [None] * E; self.since = np.zeros(E, int)   # where the moved thing last gave, and since when
        self.d0 = np.full(E, np.nan)               # how far the thing was from the goal when the verb began
        self.touched = np.zeros(E, bool)           # a pad has touched the bound thing (felt: mw_motor.motor_value)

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
            if S is not None and roles and roles[0] in self.binding and \
                    S["touch_obj"][w, :2, self.binding[roles[0]]].max() > 0.05:
                self.touched[w] = True
            if a[2] < -0.05:                                    # it means to go down (however gently)
                self.wants_down[w] = True
            A[w] = a; self.t[w] += 1
            holds = verb in HOLDS or (verb == "pull" and self.pulling[w])
            self.lost[w] = self.lost[w] + 1 if holds and S is not None and not self._touch(S, w, roles[0]) else 0
            if roles and roles[0] in self.binding:              # coming to the thing, have I pushed it the wrong way?
                dist = float(np.linalg.norm(goal[w] - self._obj(ob, w, roles[0])[3:6]))
                self.d0[w] = dist if np.isnan(self.d0[w]) else self.d0[w]
                bumped = self._coming(verb, w) and dist - self.d0[w] > BUMP
            else:
                bumped = False
            if self._moving(verb, w):                           # the verb is moving its thing: does it give?
                x = self._obj(ob, w, roles[0])[3:6]
                if self.anchor[w] is None or np.linalg.norm(x - self.anchor[w]) > GIVE:
                    self.anchor[w] = x.copy(); self.since[w] = 0
                else:
                    self.since[w] += 1
            else:
                self.anchor[w] = None; self.since[w] = 0
            if end:
                self.events[w].append(f"{verb} done"); self.i[w] += 1; self.t[w] = 0; self.mode[w] = None
                self.pulling[w] = False; self.t0[w] = None; self.lost[w] = 0; self.anchor[w] = None; self.since[w] = 0
                self.d0[w] = np.nan
                if self.i[w] >= len(self.sentence):
                    self.done[w] = True
            elif bumped:
                self.stuck[w] = True; self.events[w].append(f"{verb} bumped")
            elif self.lost[w] >= LOST and REGRASP and self.regrasps[w] < REGRASPS and \
                    self.sentence[0][0] == "grasp" and verb != "grasp":     # it slipped out of the hand: take
                self.events[w].append(f"{verb} slipped"); self.regrasps[w] += 1   # hold of it again, and go on
                self.i[w] = 0; self.t[w] = 0; self.mode[w] = None; self.lost[w] = 0; self.anchor[w] = None
                self.since[w] = 0; self.t0[w] = None
            elif self.lost[w] >= LOST:
                self.stuck[w] = True; self.events[w].append(f"{verb} dropped")
            elif self.since[w] >= STALL:
                self.stuck[w] = True; self.events[w].append(f"{verb} stalled")
            elif self.t[w] > LIMIT:
                self.stuck[w] = True; self.events[w].append(f"{verb} stuck")
        return A

    def _coming(self, verb, w):
        """Whether the verb, now, is still coming to its thing (the thing should not move yet)."""
        return (verb in ("grasp", "pull") and not self.pulling[w] and (self.mode[w] or "over") in ("over", "down")) \
            or (verb == "press" and (self.mode[w] or "come") in ("come", "in")) \
            or (verb == "push" and (self.mode[w] or "around") == "around")

    def _moving(self, verb, w):
        """Whether the verb, now, is moving its thing (not yet coming to it)."""
        return verb in HOLDS or (verb == "pull" and self.pulling[w]) or (verb == "press" and self.mode[w] == "press") \
            or (verb == "push" and self.mode[w] == "push")

    def _touch(self, S, w, role):
        k = self.binding[role]
        return S is not None and S["touch_obj"][w, 0, k] > 0.05 and S["touch_obj"][w, 1, k] > 0.05

    # ---------------------------------------------------------------- the verbs
    def _reach_goal(self, ob, S, w, h, goal):
        a = np.zeros(4, np.float32); a[0:3] = _to(h, goal); a[3] = -1.0
        return a, np.linalg.norm(goal - h) < NEAR

    def _grasp(self, ob, S, w, h, goal, role):
        x = self._obj(ob, w, role); p = x[3:6]; a = np.zeros(4, np.float32)
        if self.theta is not None and "off" in self.theta:              # learned: where the pads close, how high
            c = p + np.asarray(self.theta["off"], float) @ self.F         # the hand comes over it (mw_motor)
            above = c + np.array([0, 0, self.theta["clear"]])
        else:
            c = p + np.array([0, 0, 0.005]); above = p + np.array([0, 0, CLEAR])
        m = self.mode[w] or "over"
        if m == "over":
            a[0:3] = _to(h, above); a[3] = -1.0
            if np.linalg.norm(h[0:2] - c[0:2]) < NEAR and abs(h[2] - above[2]) < 0.03:
                m = "down"
        felt = FELT_DESCENT and self.theta is not None and "off" in self.theta
        if m == "down":
            low = c - np.array([0, 0, DEEPER]) if felt else c                # (felt: on until the hand stops)
            if felt and self.floor[w] > 0:
                low[2] = max(low[2], self.floor[w] + 0.002)
            a[0:3] = _to(h, low); a[3] = -1.0
            if h[2] - low[2] < 0.01 or self.still[w] >= 4:                 # there, or it stopped going down
                m = "close"; self.held_at[w] = h.copy() if felt else None
        if m == "close":
            a[0:3] = _to(h, self.held_at[w] if self.held_at[w] is not None else c); a[3] = 1.0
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

    def _carry_over(self, ob, S, w, h, goal, role):
        """Carry X to the goal from above: up until it is clear over the goal's height, across, then down onto it (a
        thing goes onto a shelf, or into a basket, from above)."""
        x = self._obj(ob, w, role); p = x[3:6]; a = np.zeros(4, np.float32); a[3] = 1.0
        lift = self.theta["lift"] if self.theta is not None and "lift" in self.theta else CLEAR   # (learned: mw_motor)
        need = max(goal[2] + lift, self.over_z if self.over_z is not None else -np.inf)   # (and above what is seen
        high = max(need, p[2]) if self.mode[w] in (None, "up") else self.z0[w]            # in the way)
        m = self.mode[w] or "up"
        if m == "up":
            want = np.array([p[0], p[1], high])
            if p[2] > need - 0.01:
                m = "across"; self.z0[w] = max(need, p[2]); high = self.z0[w]
        if m == "across":
            want = np.array([goal[0], goal[1], high])
            if np.linalg.norm(goal[0:2] - p[0:2]) < NEAR:
                m = "down"
        if m == "down" and self.rests:                     # set it down on what the goal rests on, until it rests
            want = np.array([goal[0], goal[1], goal[2] - SET]); self.zs[w] = (self.zs[w] + [p[2]])[-SETTLED:]
            sat = len(self.zs[w]) == SETTLED and self.zs[w][0] - p[2] < 0.002 and p[2] < goal[2] + AT_GOAL
            a[0:3] = _to(h, h + (want - p)); self.mode[w] = m
            return a, bool(sat and np.linalg.norm(goal[0:2] - p[0:2]) < AT_GOAL)
        if m == "down":
            want = goal
        a[0:3] = _to(h, h + (want - p)); self.mode[w] = m
        return a, np.linalg.norm(goal - p) < AT_GOAL

    def _carry_around(self, ob, S, w, h, goal, role):
        """Carry X around what is in the way: first to the point beside it (via), then to the goal."""
        x = self._obj(ob, w, role); p = x[3:6]; a = np.zeros(4, np.float32); a[3] = 1.0
        m = self.mode[w] or ("via" if self.via is not None else "goal")
        if m == "via":
            a[0:3] = _to(h, h + (self.via - p))
            if np.linalg.norm(self.via - p) < 0.03:
                m = "goal"
        if m == "goal":
            a[0:3] = _to(h, h + (goal - p))
        self.mode[w] = m
        return a, m == "goal" and np.linalg.norm(goal - p) < AT_GOAL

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
        th = self.theta if self.theta is not None and "side" in self.theta else None
        if th is not None:                                      # learned (mw_motor): the side, how far, how high
            from step1.external.mw_motor import side_world
            side = side_world(th["side"], d); start = x[3:6] + side * th["stand"] + np.array([0, 0, th["dz"]])
            over = th["clear"]
        else:
            side = self.side if self.side is not None else -d
            start = x[3:6] + side * (0.03 if self.side is None else STANDOFF)   # by default: away from where it must go
            over = CLEAR
        if self.floor[w] > 0:                                   # a low thing is pressed as low as the hand reaches
            start[2] = max(start[2], self.floor[w] + 0.002)
        m = self.mode[w] or "come"
        below = (d[2] > UP if self.side is None else side[2] < -0.5) if th is None else side[2] < -0.5
        if m == "come" and below:                               # it must go up: come at it from below, never over it
            back = start + side * over
            if self.floor[w] > 0:
                back[2] = max(back[2], self.floor[w] + 0.002)
            a[0:3] = _to(h, back)
            if np.linalg.norm(h - back) < 0.015:
                m = "in"
        elif m == "come":
            a[0:3] = self._via(h, start, max(start[2], x[5]) + over)
            if np.linalg.norm(h[0:2] - start[0:2]) < 0.015 and (abs(h[2] - start[2]) < 0.015 or self.still[w] >= 4):
                m = "press"
        if m == "in":                                           # along the way, until the hand meets it
            a[0:3] = _to(h, x[3:6])
            met = S is not None and S["touch_obj"][w, :2, self.binding[role]].max() > 0.05
            if met or np.linalg.norm(h - start) < 0.015:
                m = "press"
        if m == "press":
            if self.t0[w] is None:
                self.t0[w] = x[3:6].copy(); self.trail[w] = []
            self.trail[w] = (self.trail[w] + [x[3:6].copy()])[-6:]
            moved, lately = x[3:6] - self.t0[w], x[3:6] - self.trail[w][0]
            if np.linalg.norm(lately) > 0.003 and float(lately @ d) > 0:     # it gives this way now: push the way it
                d = lately / np.linalg.norm(lately)                          # gives (a lever's arc turns as it goes)
            elif np.linalg.norm(moved) > 0.005 and float(moved @ d) > 0:
                d = moved / np.linalg.norm(moved)
            a[0:3] = _to(h, x[3:6] + d * 0.03)
            past = (d if self.side is None else -self.side) if th is None else -side   # through it, from where it came
            if float((h - x[3:6]) @ past) > 0.01:              # the hand slipped past it: come at it again
                m = "come"; self.t0[w] = None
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
