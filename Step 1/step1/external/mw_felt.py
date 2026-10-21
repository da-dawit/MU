"""The scene's solids, felt by touch (math/19 §2.2; ADR-E64). MU is Dawit Chun's idea.

  fmap = FeltMap(); touch(pool, i, fmap, places)     # lower the open hand at places until it stops: what is solid there
  im = FeltImagine(fmap, p, half)                     # mw_probe.Imagine's interface, answered from what was felt
  rel = felt_goal_relations(fmap, p, half, goal)      # mw_probe.goal_relations, from the felt map

MU has no vision, and the benchmark gives no geometry. A blind person learns a room by touch, and so does MU. It lowers
its open hand at places and feels where it stops: on the table, on a shelf, on a box, on top of a wall (haptic
exploration: Lederman & Klatzky 1987). The stops make a height map: up to there it is solid. A thing imagined against
it rests on it or cuts into it, as against the world itself, and the thought experiments that imagine the end
(mw_probe.goal_relations) then need nothing from the simulator.

Places never touched are taken to be as low as the lowest surface felt (the table): MU assumes nothing is there until
it has felt something. A height map cannot hold an overhang (under a shelf, inside a hole in a wall). That needs touch
from the side, which is not done yet.
"""
from __future__ import annotations

import numpy as np

from step1.external.mw_probe import STEP, CUT, DEEP, TOP, RISE, AIR, UP

REACH = 0.03                    # a felt place stands for the table around it this far (m)
FINGER = 0.006                  # the pad's half thickness below its felt point (m)


class FeltMap:
    """Heights of the solid, felt at places: (x, y, top). Unknown places: the lowest top felt (the table)."""

    def __init__(self):
        self.P = np.zeros((0, 2)); self.H = np.zeros(0)

    def __len__(self):
        return len(self.H)

    def add(self, xy, top):
        self.P = np.vstack([self.P, np.asarray(xy, float)[None, :2]]); self.H = np.append(self.H, float(top))

    def floor(self):
        return float(self.H.min()) if len(self.H) else 0.0

    def top(self, xy, half=(0.0, 0.0)):
        """The highest solid felt under a footprint centred at xy with half-sizes `half` (m)."""
        if not len(self.H):
            return 0.0
        d = np.abs(self.P - np.asarray(xy, float)[None, :2]) - np.asarray(half, float)[None, :2]
        under = (d <= REACH).all(1)
        return float(self.H[under].max()) if under.any() else self.floor()


def touch(pool, i, fmap, places, high=0.35, steps=80, budget=None):
    """Lower the open hand at each place (x, y) until it stops, for real (counted steps): the pads' height at the stop
    is the top of what is solid there. When an episode runs out, it goes on in the next (the pool's task held), unless
    `budget` is given: then it stops when that many steps are used, and never starts an episode itself (inside a
    benchmark's episodes). Returns the steps taken."""
    from step1.external import mw_objects as MO
    O = pool._last[i][0]; used = 0
    rec, pool.recorder = pool.recorder, None            # touch is a sense for the scene's solids, not experience for the
    try:                                                # world model: an open hand pressed down on things and surfaces
        return _touch(pool, i, fmap, places, high, steps, budget, MO, O, used)   # taught it that things do not move
    finally:                                            # (OBS 5.174: imagined structure 8% right with it, 67% without)
        pool.recorder = rec


def _touch(pool, i, fmap, places, high, steps, budget, MO, O, used):
    for xy in places:
        if budget is not None and used >= budget:
            break
        xy = np.asarray(xy, float)[:2]
        for phase, z in (("over", high), ("down", -0.2)):
            last_z, still = None, 0
            for _ in range(steps):
                if budget is not None and used >= budget:
                    break
                h = O[0, MO.HAND]; tgt = np.array([xy[0], xy[1], z])
                a = np.r_[np.clip((tgt - h) / MO.ACTION_SCALE * 0.1, -1, 1), -1.0]
                if phase == "down" and np.linalg.norm(h[:2] - xy) > 0.02:
                    a[2] = 0.0                                          # over the place first
                O, R, d, info, S = pool.step_one(i, a.astype(np.float32)); used += 1
                if d:                                                   # the episode ran out: a new one, the same
                    O_all, _ = pool.reset(); O = O_all[i:i + 1]         # task held (pool.hold_task)
                if phase == "over" and np.linalg.norm(O[0, MO.HAND] - tgt) < 0.02:
                    break
                if phase == "down":
                    z_now = float(S["tips"][0, :2, 2].min())
                    still = still + 1 if last_z is not None and last_z - z_now < 0.0003 else 0
                    last_z = z_now
                    if still >= 4:                                      # it stopped: something solid here,
                        if S["touch_obj"][0, :2].max() < 0.05:          # unless it is a thing, not the scene
                            fmap.add(xy, z_now - FINGER)
                        break
    return used


class FeltImagine:
    """A thing (its point p0, half-extents `half`) imagined at other places against the felt map: mw_probe.Imagine's
    interface (cut, surface, clear, done), with no simulator."""

    def __init__(self, fmap, p0, half):
        self.fmap, self.p0, self.half, self.n = fmap, np.asarray(p0, float), np.asarray(half, float), 0

    def cut(self, p):
        """How deep the thing would cut into the felt solid, its point at p (m)."""
        self.n += 1
        return max(0.0, self.fmap.top(p[:2], self.half[:2]) - (p[2] - self.half[2]))

    def surface(self, xy):
        """Where the thing's point would rest if lowered at xy."""
        return self.fmap.top(xy, self.half[:2]) + self.half[2]

    def clear(self, a, b, spare=0.02):
        a, b = np.asarray(a, float), np.asarray(b, float); L = float(np.linalg.norm(b - a))
        for s in np.arange(spare, L - spare, STEP):
            if self.cut(a + (b - a) * s / L) > DEEP:
                return False
        return True

    def done(self):
        pass


def felt_goal_relations(fmap, p, half, goal):
    """The goal's situation (mw_probe.goal_relations' relations), from the felt map: {relation: 1.0}, and the number
    of imagined placements."""
    im = FeltImagine(fmap, p, half); goal = np.asarray(goal, float)
    here, there = im.surface(p[:2]), im.surface(goal[:2])
    if goal[2] - there > AIR:
        out = {"goal_in_air": 1.0}
    elif goal[2] < there - RISE:
        out = {"goal_inside": 1.0}
    elif there - here > RISE:
        out = {"goal_raised": 1.0}
    elif there - here < -RISE:
        out = {"goal_sunken": 1.0}
    else:
        out = {"goal_level": 1.0}
    out["straight_clear" if im.clear(p, goal) else "straight_blocked"] = 1.0
    high = max(p[2], goal[2]) + UP; a, b = np.array([p[0], p[1], high]), np.array([goal[0], goal[1], high])
    out["over_clear" if im.clear(p, a) and im.clear(a, b, spare=0.0) and im.clear(b, goal) else "over_blocked"] = 1.0
    return out, im.n


def places_to_touch(p, goal, n_way=4, ring=0.06):
    """Where to touch before imagining the end: along the way from the thing to the goal, and around the goal."""
    p, goal = np.asarray(p, float), np.asarray(goal, float)
    way = [p[:2] + (goal[:2] - p[:2]) * s for s in np.linspace(0.2, 1.0, n_way)]
    around = [goal[:2] + ring * np.array([np.cos(t), np.sin(t)]) for t in np.linspace(0, 2 * np.pi, 4, endpoint=False)]
    return way + around + [p[:2] + np.array([ring, 0.0])]
