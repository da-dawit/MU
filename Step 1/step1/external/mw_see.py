"""Seeing what places are for (OBS 5.181). MU is Dawit Chun's idea.

  seen = SeenMap.look(pool, i)                  # an overhead depth view of the scene, MU's own arm left out
  x = seen.place(p, start)                      # how a place looks: what it affords a thing put there
  places = GoalPlaces(); places.point(x, True)  # in practice: the parent points to where the goal is (and not at the rest)
  ranked = places.where(seen, start, n=6)       # alone, in a new scene: the places that look most like where things go

Meta-World shows MU one or two things and nothing of the scene: not the peg a ring goes over, the box a lid goes on,
the bin a cube goes into, or the wall in the way. MU found each goal by hot and cold from the reward alone, and in a
task like those it often never found it (OBS 5.180). A child sees a box and knows what it is for.

**Seeing.** A depth view from above the table (rays straight down at every 2 cm, the robot's own body left out, as a
body knows its own arm) gives the height of whatever is there. The things MU can move are left out too: they are not
where things go.

**How a place looks**, in what it affords a thing put there:
- the surface under it, against the table: raised (a box, a peg, a shelf's top) or not;
- how far above that surface it is: resting on it, held up in the air, or under it (inside a shelf);
- whether what is around it is higher (a bin, a hole: it would be held in) or lower (a peak: it would sit on top);
- the highest thing near it (a wall, a shelf's side);
- how far it is from where the thing started.

**What places are for**, as felt instances (as in the gut, mu_gut.Gut): in practice the parent points to the goal of
each task, and the child keeps how that place looked (+1) against how other places of the same scene looked (-1). So a
place feels like where things go as far as places that looked like it were goals more often than the places around
them: a flat table where any point may be the goal says little; a peg's top, a bin's inside or a shelf says much. In
a new scene, alone, MU first brings a thing to the places that feel most like where things go.
"""
from __future__ import annotations

import numpy as np

from step1.external.mu_gut import Gut

LO, HI, STEP = np.array([-0.5, 0.35]), np.array([0.5, 1.0]), 0.02   # the table seen from above, every 2 cm (m)
TOP = 1.0             # the rays start this high (m)
SCALE = 0.1           # heights are felt in tenths of a metre
THING = 0.05          # a thing MU can move hides this much of the view around it (m)
import os as _os
SEEN_TOP = _os.environ.get("MU_GRASP_SEEN", "0") == "1"   # each thing's top, seen closely (OBS 5.248): how high a
FINE = 0.005          # hand may close on it (mw_motor.grasp_top); the close look's spacing (m)
RING = (0.03, 0.07)   # what is around a place: this far from it (m)
NEAR = 0.12           # the highest thing near a place: within this (m)
HEIGHTS = (0.02, 0.1, 0.2, 0.3)   # places tried at each spot: resting on what is there, and held this high above it
APART = 0.06          # the places MU tries first are at least this far apart (m)


class SeenMap:
    def __init__(self, H, table, unders=(), shapes=(), tops=()):
        self.H, self.table, self.unders = H, table, list(unders)   # unders: (thing's place, what it stands on)
        self.tops = list(tops)                                     # (MU_GRASP_SEEN) each thing's top, seen closely
        self.shapes = list(shapes)                                 # (thing's place, its footprint: offsets (m, 2))
        self.xs = np.arange(LO[0], HI[0] + 1e-9, STEP); self.ys = np.arange(LO[1], HI[1] + 1e-9, STEP)

    @classmethod
    def look(cls, pool, i, things=()):
        """The overhead view of env i's scene now; `things`: positions of the things MU can move (left out)."""
        import mujoco
        u = pool.envs[i].unwrapped; m, d = u.model, u.data
        root = m.body_rootid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")]
        mine = np.flatnonzero(m.body_rootid[m.geom_bodyid] == root)        # the robot's own body
        groups = m.geom_group.copy(); m.geom_group[mine] = 5
        see = np.array([1, 1, 1, 1, 1, 0], np.uint8); gid = np.zeros(1, np.int32)
        xs = np.arange(LO[0], HI[0] + 1e-9, STEP); ys = np.arange(LO[1], HI[1] + 1e-9, STEP)
        H = np.full((len(xs), len(ys)), np.nan)
        try:
            for a, x in enumerate(xs):
                for b, y in enumerate(ys):
                    r = mujoco.mj_ray(m, d, np.array([x, y, TOP]), np.array([0.0, 0.0, -1.0]), see, 1, -1, gid)
                    if r >= 0:
                        H[a, b] = TOP - r
        finally:
            m.geom_group[:] = groups
        table = float(np.nanpercentile(H, 30)) if np.isfinite(H).any() else 0.0   # the lowest wide surface (a
        H = np.where(np.isfinite(H), H, table)                                    # block may cover half the view)
        X, Y = np.meshgrid(xs, ys, indexing="ij"); unders, shapes, tops = [], [], []
        for p in things:                                                   # what MU can move is not the scene:
            d2 = (X - p[0]) ** 2 + (Y - p[1]) ** 2                         # under it is what it stands on, seen
            ring = H[(d2 >= THING ** 2) & (d2 <= (THING + 0.03) ** 2)]     # beside it (lower than it), or else
            low = ring[ring < p[2] - 0.005]                                # the table (in a hole)
            under = float(low.max()) if len(low) else table
            cells = _footprint(H, X, Y, p, under)                          # its shape, seen from above
            if SEEN_TOP:                                                   # (its top, seen closely)
                tops.append(_close_top(m, d, see, X[cells | (d2 < THING ** 2)], Y[cells | (d2 < THING ** 2)], p))
            H[cells] = under; H[d2 < THING ** 2] = under
            unders.append((np.asarray(p, float).copy(), under))
            shapes.append((np.asarray(p, float).copy(), np.stack([X[cells] - p[0], Y[cells] - p[1]], 1)))
        return cls(H, table, unders, shapes, tops)

    def shape(self, p):
        """The footprint of the thing at p (offsets from its point, (m, 2)): what of it MU saw from above."""
        for q, f in self.shapes:
            if np.linalg.norm(np.asarray(p[:2]) - q[:2]) < 0.02 and len(f):
                return f
        return np.zeros((1, 2))

    def top(self, k):
        """Thing k's top as seen closely when it was looked at (MU_GRASP_SEEN), or None."""
        tops = getattr(self, "tops", [])
        return tops[k] if k < len(tops) and tops[k] is not None else None

    def thing(self, k):
        """Thing k as first seen: where it stood, what it stood on, its footprint."""
        (p, under), (_, foot) = self.unders[k], self.shapes[k]
        return p, under, foot if len(foot) else np.zeros((1, 2))

    def rest(self, q, footprint):
        """Where a thing with this footprint, its point put at q, would stand: the highest surface under it."""
        return max(self.height(q[0] + o[0], q[1] + o[1]) for o in footprint[:: max(1, len(footprint) // 40)])

    def under(self, p):
        """What a thing at p stands on (its height), as seen when it was looked at."""
        for q, u in self.unders:
            if np.linalg.norm(np.asarray(p[:2]) - q[:2]) < 0.02:
                return u
        return self.height(p[0], p[1])

    def path_top(self, a, b, step=0.01):
        """The highest surface seen under the straight way from a to b (in plan): what a thing carried along it must
        pass over (the things MU can move left out, as in the view)."""
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]; n = max(2, int(np.linalg.norm(b - a) / step) + 1)
        return max(self.height(*(a + (b - a) * t)) for t in np.linspace(0.0, 1.0, n))

    def height(self, x, y):
        """The seen height at (x, y)."""
        a = int(np.clip(np.round((x - LO[0]) / STEP), 0, len(self.xs) - 1))
        b = int(np.clip(np.round((y - LO[1]) / STEP), 0, len(self.ys) - 1))
        return float(self.H[a, b])

    def _around(self, x, y, r0, r1):
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij"); d2 = (X - x) ** 2 + (Y - y) ** 2
        sel = (d2 >= r0 ** 2) & (d2 <= r1 ** 2)
        return self.H[sel] if sel.any() else np.array([self.height(x, y)])

    def place(self, p, start):
        """How place p looks (5,): the surface under it against the table, how far above that surface it is, what is
        around it against that surface, the highest thing near it, how far it is from where the thing started."""
        x, y, z = float(p[0]), float(p[1]), float(p[2]); s = self.height(x, y)
        ring = self._around(x, y, *RING); near = self._around(x, y, 0.0, NEAR)
        return np.array([(s - self.table) / SCALE, np.clip((z - s) / SCALE, -4, 4), (np.mean(ring) - s) / SCALE,
                         (np.max(near) - s) / SCALE, np.linalg.norm(np.asarray(p[:2]) - np.asarray(start[:2])) / 0.3])

    def candidates(self, every=2):
        """Places to consider: at every other spot of the view, resting on what is there and held above it, and, under
        a raised surface, at heights below it (inside a shelf)."""
        out = []
        for a in range(0, len(self.xs), every):
            for b in range(0, len(self.ys), every):
                x, y, s = self.xs[a], self.ys[b], self.H[a, b]
                out += [(x, y, s + h) for h in HEIGHTS]
                if s > self.table + 0.08:
                    out += [(x, y, z) for z in np.arange(self.table + 0.1, s - 0.04, 0.1)]
        return np.array(out)


def structures(seen, k, n=4):
    """Places on or in what MU sees of the scene, for thing k (the MU jump's `onto`): the top of each raised
    structure and the bottom of each sunken one (joined cells 3 cm above or 2 cm below the table), the largest and
    tallest first, none where the thing stands; the thing's point there, at its resting height."""
    start, under, foot = seen.thing(k); lift = max(float(start[2]) - under, 0.005)
    found = []
    for mask, raised in ((seen.H > seen.table + 0.03, True), (seen.H < seen.table - 0.02, False)):
        left = mask.copy()
        while left.any():
            a, b = np.argwhere(left)[0]; comp, todo = [], [(a, b)]; left[a, b] = False
            while todo:
                c, d = todo.pop(); comp.append((c, d))
                for dc, dd in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    e, f = c + dc, d + dd
                    if 0 <= e < left.shape[0] and 0 <= f < left.shape[1] and left[e, f]:
                        left[e, f] = False; todo.append((e, f))
            cells = np.array(comp); xs, ys = seen.xs[cells[:, 0]], seen.ys[cells[:, 1]]
            h = seen.H[cells[:, 0], cells[:, 1]]; cx, cy = float(xs.mean()), float(ys.mean())
            if np.min((xs - start[0]) ** 2 + (ys - start[1]) ** 2) < 0.04 ** 2:
                continue                                                   # where the thing stands
            z = (float(np.median(h)) if raised else float(np.median(h))) + lift
            found.append((len(cells) * abs(float(np.median(h)) - seen.table), np.array([cx, cy, z])))
    found.sort(key=lambda t: -t[0])
    return [q for _, q in found[:n]]


def _close_top(m, d, see, fx, fy, p):
    """The highest point of a thing seen closely from above (every FINE m over its footprint fx, fy, and a cell
    around it), the robot's own body left out as in the view; its point's height if nothing is hit."""
    import mujoco
    if not len(fx):
        return float(p[2])
    gx = np.arange(fx.min() - STEP, fx.max() + STEP + 1e-9, FINE); gy = np.arange(fy.min() - STEP, fy.max() + STEP + 1e-9, FINE)
    G = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
    G = G[((G[:, None, 0] - fx[None]) ** 2 + (G[:, None, 1] - fy[None]) ** 2).min(1) <= STEP ** 2]
    root = m.body_rootid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")]
    mine = np.flatnonzero(m.body_rootid[m.geom_bodyid] == root)
    groups = m.geom_group.copy(); m.geom_group[mine] = 5; gid = np.zeros(1, np.int32); top = -np.inf
    try:
        for x, y in G:
            r = mujoco.mj_ray(m, d, np.array([x, y, TOP]), np.array([0.0, 0.0, -1.0]), see, 1, -1, gid)
            if r >= 0:
                top = max(top, TOP - r)
    finally:
        m.geom_group[:] = groups
    return float(top) if np.isfinite(top) else float(p[2])


def _footprint(H, X, Y, p, under, reach=0.2):
    """The cells of the view that are the thing at p: raised above what it stands on, joined to its point, within
    `reach` of it."""
    raised = (H > under + 0.005) & ((X - p[0]) ** 2 + (Y - p[1]) ** 2 < reach ** 2)
    a0, b0 = np.unravel_index(np.argmin((X - p[0]) ** 2 + (Y - p[1]) ** 2), X.shape)
    seen, todo = np.zeros_like(raised), []
    for a in range(max(a0 - 1, 0), min(a0 + 2, X.shape[0])):              # start at its point (or beside it)
        for b in range(max(b0 - 1, 0), min(b0 + 2, X.shape[1])):
            if raised[a, b]:
                todo.append((a, b)); seen[a, b] = True
    while todo:
        a, b = todo.pop()
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                c, d = a + da, b + db
                if 0 <= c < X.shape[0] and 0 <= d < X.shape[1] and raised[c, d] and not seen[c, d]:
                    seen[c, d] = True; todo.append((c, d))
    return seen


def seen_goals(seen, k, rng, n=6, rise=0.03):
    """Where free thing k could be put, from what MU saw of the scene before acting (the honest stand-in for play's
    imagined resting places, mw_mind.own_goals, which lowered the thing in a copy of the simulator): spots of the reach,
    the most unusual surfaces first (raised or sunken against where it stood), then level ones, and two in the air."""
    start, here, foot = seen.thing(k)                                      # where it stood, on what, its shape:
    lift = max(float(start[2]) - here, 0.005)                              # how it rests (its half height); it
    xy = np.stack([rng.uniform(-0.25, 0.25, 4 * n), rng.uniform(0.45, 0.9, 4 * n)], 1)   # highest thing under it
    h = np.array([seen.rest((x, y), foot) for x, y in xy])
    odd = sorted([j for j in range(len(h)) if abs(h[j] - here) > rise], key=lambda j: -abs(h[j] - here))
    level = [j for j in range(len(h)) if abs(h[j] - here) <= rise]
    picks = odd[: (n - 2) // 2] + level[: n - 2 - min(len(odd), (n - 2) // 2)]
    goals = [np.array([xy[j, 0], xy[j, 1], h[j] + lift]) for j in picks]
    for j in range(len(xy) - 2, len(xy)):
        goals.append(np.array([xy[j, 0], xy[j, 1], max(h[j], here) + lift + rng.uniform(0.08, 0.2)]))
    return goals


class GoalPlaces:
    def __init__(self, bandwidth=0.5):
        self.gut = Gut(bandwidth=bandwidth, cap=60000)
        self.n_goals = 0

    def point(self, x, goal, w=1.0):
        """The parent points: this place is (goal) or is not where the thing goes."""
        self.gut.write(x, 1.0 if goal else -1.0, w)
        self.n_goals += int(goal)

    def teach(self, seen, goal, start, rng, n_other=40):
        """One task's goal, pointed at, against other places of the same scene."""
        self.point(seen.place(goal, start), True, w=float(n_other) / 4)
        C = seen.candidates()
        for c in C[rng.choice(len(C), min(n_other, len(C)), replace=False)]:
            if np.linalg.norm(c - goal) > 0.08:
                self.point(seen.place(c, start), False)

    def where(self, seen, start, n=6, exclude=0.08):
        """The n places of a scene that feel most like where things go (at least APART apart, none at the start)."""
        C = seen.candidates()
        C = C[np.linalg.norm(C[:, :2] - np.asarray(start[:2]), axis=1) > exclude]
        if not len(C):
            return []
        X = np.stack([seen.place(c, start) for c in C])
        v, mass, _ = self.gut.value(X)
        order = np.argsort(-(v * np.minimum(mass, 1.0))); out = []
        for j in order:
            if all(np.linalg.norm(C[j] - q) > APART for q in out):
                out.append(C[j])
            if len(out) >= n:
                break
        return [np.asarray(q, float) for q in out]
