"""Isomorphic thinking with relations: where a goal stood against the structures of a scene, carried to a new scene by
mapping structure onto structure (OBS 5.187). MU is Dawit Chun's idea.

  sc = Scene.read(seen, k)                      # what MU sees: thing k, and the structures of the scene (mw_see)
  ex = Explanation.of(sc, goal)                 # in practice: where the goal stood against them (insight, or the parent)
  goals = analogies(Scene.read(seen2, k2), [ex, ...])   # alone, in a new scene: the same relation, mapped: goal places

Learned goal places compared how places look (mw_see.GoalPlaces, OBS 5.181) and carried nothing across tasks. People
carry relations, not looks (Gentner 1983: structure mapping prefers relations to attributes; systematicity): "behind
the wall", "in the hole", "on the peg", "out of the hole, up".

**A scene, as MU sees it.** Its structures are the joined regions of the depth view raised above the table or sunken
below it (mw_see), the table's own edge left out. Each is a wall (long and thin), a peg (narrow), a block, or a hole.
How the thing stands to each is its body-frame offset from it (toward the arm, to the side, up) and whether it stands
on or in it.

**An explanation** is where a goal stood: against the structure nearest it, in the body's terms at that structure (in
front of or behind, beside, how high against its top), or, with no structure near, against where the thing started.

**Mapping.** A structure of the new scene stands for the explanation's when it is of the same kind (a peg may slip to a
block, at a cost) and the thing stands to it as the thing stood to the explanation's (in front of the wall, in the
hole). The goal is then put where the relation puts it: the same offsets, in the new scene's body frame at the mapped
structure. The best-mapped explanations give the places first.

  schemas = induce(explanations)                # what explanations of different tasks share (comparison)
  places = schema_places(sc, schemas)           # where a schema puts the goal in a new scene: (place, schema, structure)

**Schemas.** One explanation carried alone put wrong places first (OBS 5.211): a single case does not say which of its
relations matter. People who compare two cases that share a structure keep what they share, a schema, and only that
carries (Gick & Holyoak 1983; Gentner's structural alignment). Explanations of at least two tasks make a schema when
they share a skeleton: the structure's kind, how the thing stood to it at the start (in front of it, toward the arm;
behind it; beside it; over it) and how the goal stood to it; and their offsets agree (AGREE) on all but at most one
axis. The offsets that agree are averaged; the one that differed is free, over the range seen. Push-wall's goal (behind
the wall, on the table) and reach-wall's (behind it, in the air) make "behind the wall, at a height in the range
seen". Explanations of one task alone make none (nothing was compared), nor do relations to where the thing started
(no structure to map).

**Binding.** In a new scene a schema binds to every structure of its kind (no slippage across kinds) that the thing
stands to as it stood in the schema. Its places are its offsets in the body's terms at that structure: the
structure's size and where it stands do not count. The free axis is swept every SWEEP, highest first, so the first
carry clears what MU sees and each later place is a short move down. No place is below the table's top. Lesioned,
the schemas give as many places, tried in the same order, but each drawn at random within reach, bound to nothing:
what the experiment does without the relation that chose its places.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EDGE = 0.8            # a region this wide is the table's edge, in every scene: not a structure (m)
NEAR = 0.15           # a goal this near a structure (in plan) stands against it (m)
SLIP = {("peg", "block"): 0.5, ("block", "peg"): 0.5, ("wall", "block"): 0.3, ("block", "wall"): 0.3}
BESIDE = 0.03         # a place this near a structure's middle, toward the arm or away, is beside it, not in front (m)
AGREE = 0.12          # a schema: explanations whose offsets agree this well on all but at most one axis (m)
SWEEP = 0.06          # ... the axis that differed is swept this finely (m)
APART = 0.03          # schema places nearer than this to an earlier one are the same place (m)
AXES = ("toward the arm", "to the side", "up")
FLOOR = 0.0           # the table's top (Meta-World's frame): no place below it (m)
REACH = (np.array([-0.5, 0.35, FLOOR]), np.array([0.5, 1.0, 0.3]))   # lesioned schemas: places at random in the
                      # table seen from above (mw_see), up to as high as goals are seen to stand (m)


def _frame(p, body):
    t = np.asarray(body, float) - np.asarray(p, float); t[2] = 0.0
    t = t / max(np.linalg.norm(t), 1e-9)
    return t, np.array([-t[1], t[0], 0.0]), np.array([0.0, 0.0, 1.0])


@dataclass
class Structure:
    kind: str                 # wall, peg, block, hole
    c: np.ndarray             # its middle, in plan, at its top (x, y, top)
    size: np.ndarray          # its extent in plan (dx, dy)
    cells: np.ndarray = field(default=None, repr=False)


@dataclass
class Scene:
    start: np.ndarray         # where the thing stands
    structures: list
    body: np.ndarray

    @classmethod
    def read(cls, seen, k, body=(0.0, 0.0, 0.0)):
        """Thing k and the structures MU saw (seen: mw_see.SeenMap taken before acting)."""
        start = np.asarray(seen.thing(k)[0], float)
        out = []
        for mask, sunk in ((seen.H > seen.table + 0.02, False), (seen.H < seen.table - 0.015, True)):
            left = mask.copy()
            while left.any():
                a, b = np.argwhere(left)[0]; comp, todo = [], [(a, b)]; left[a, b] = False
                while todo:
                    c, d = todo.pop(); comp.append((c, d))
                    for dc, dd in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        e, f = c + dc, d + dd
                        if 0 <= e < left.shape[0] and 0 <= f < left.shape[1] and left[e, f]:
                            left[e, f] = False; todo.append((e, f))
                cells = np.array(comp)
                if len(cells) < 2:
                    continue
                xs, ys = seen.xs[cells[:, 0]], seen.ys[cells[:, 1]]; h = seen.H[cells[:, 0], cells[:, 1]]
                dx, dy = float(np.ptp(xs)) + 0.02, float(np.ptp(ys)) + 0.02
                if max(dx, dy) > EDGE:
                    continue                                       # the table's edge
                top = float(h.max() if not sunk else h.min())
                kind = "hole" if sunk else ("wall" if max(dx, dy) >= 4 * min(dx, dy) else
                                            "peg" if max(dx, dy) <= 0.06 else "block")
                out.append(Structure(kind, np.array([float(xs.mean()), float(ys.mean()), top]), np.array([dx, dy]),
                                     np.stack([xs, ys], 1)))
        return cls(start, out, np.asarray(body, float))

    def relation(self, p, s):
        """How place p stands to structure s, in the body's terms at s: (toward the arm, to the side, up against its
        top), and whether p is over it in plan."""
        t, side, _ = _frame(s.c, self.body); d = np.asarray(p, float) - s.c
        over = bool(s.cells is not None and np.min(np.linalg.norm(s.cells - np.asarray(p[:2])[None], axis=1)) < 0.025)
        return np.array([float(d[:2] @ t[:2]), float(d[:2] @ side[:2]), float(d[2])]), over


@dataclass
class Explanation:
    kind: str                 # the structure's kind, or "start"
    rel: np.ndarray           # the goal's offset in the body's terms at the structure (or at the start)
    over: bool                # the goal over the structure in plan
    thing_rel: np.ndarray     # how the thing stood to the structure at the start
    thing_over: bool
    source: str = ""

    @classmethod
    def of(cls, sc, goal, source=""):
        goal = np.asarray(goal, float)
        near = [s for s in sc.structures if np.min(np.linalg.norm(s.cells - goal[None, :2], axis=1)) < NEAR]
        if near:
            s = min(near, key=lambda s_: np.min(np.linalg.norm(s_.cells - goal[None, :2], axis=1)))
            rel, over = sc.relation(goal, s); trel, tover = sc.relation(sc.start, s)
            return cls(s.kind, rel, over, trel, tover, source)
        t, side, _ = _frame(sc.start, sc.body); d = goal - sc.start
        return cls("start", np.array([float(d[:2] @ t[:2]), float(d[:2] @ side[:2]), float(d[2])]), False,
                   np.zeros(3), False, source)


def _place(sc, s, rel):
    """The place standing to structure s (or to the start, s None) as rel says."""
    base = sc.start if s is None else s.c
    t, side, _ = _frame(base, sc.body)
    return np.array([*(base[:2] + rel[0] * t[:2] + rel[1] * side[:2]), base[2] + rel[2]])


def analogies(sc, explanations, n=4, apart=0.06, lesion=False, rng=None):
    """Goal places for the new scene, best-mapped first: (place, score, explanation). lesion: no structure mapping:
    each explanation's relation is put against a structure drawn at random, whatever its kind and however the thing
    stands to it (what isomorphic thinking adds)."""
    if lesion:
        rng = rng or np.random.default_rng(0); cand = []
        for ex in explanations:
            s = sc.structures[int(rng.integers(len(sc.structures)))] if sc.structures and ex.kind != "start" else None
            cand.append((_place(sc, s, ex.rel), float(rng.random()), ex))
        cand.sort(key=lambda c: -c[1]); out = []
        for p, f, ex in cand:
            if all(np.linalg.norm(p - q) > apart for q, _, _ in out):
                out.append((p, f, ex))
            if len(out) >= n:
                break
        return out
    cand = []
    for ex in explanations:
        if ex.kind == "start":
            cand.append((_place(sc, None, ex.rel), 0.3, ex))           # a relation to nothing seen: weak
            continue
        for s in sc.structures:
            fit = 1.0 if s.kind == ex.kind else 1.0 - SLIP.get((ex.kind, s.kind), 1.0)
            if fit <= 0:
                continue
            trel, tover = sc.relation(sc.start, s)                     # the thing stands to it as it stood then?
            same_side = 1.0 if np.sign(trel[0]) == np.sign(ex.thing_rel[0]) or abs(ex.thing_rel[0]) < 0.03 else 0.4
            fit *= same_side * (1.0 if tover == ex.thing_over else 0.5)
            cand.append((_place(sc, s, ex.rel), fit, ex))
    cand.sort(key=lambda c: -c[1]); out = []
    for p, f, ex in cand:
        if all(np.linalg.norm(p - q) > apart for q, _, _ in out):
            out.append((p, f, ex))
        if len(out) >= n:
            break
    return out


def stance(rel, over):
    """How a place stands to a structure, in words, from its offset in the body's terms there and whether it is over
    the structure in plan: over it, in front of it (toward the arm), behind it, or beside it."""
    return "over" if over else "in front of" if rel[0] > BESIDE else "behind" if rel[0] < -BESIDE else "beside"


def task_of(ex):
    """The task an explanation is of, whoever explained it (the parent pointing, or MU itself: " (own)")."""
    return ex.source.replace(" (own)", "")


@dataclass
class Schema:
    kind: str                 # the structure's kind
    thing: str                # how the thing stood to it at the start (stance)
    goal: str                 # ... and how the goal stood to it
    rel: np.ndarray           # the goal's offset in the body's terms at the structure: the mean where they agreed
    free: int | None = None   # the axis on which they differed (AXES), or None
    lo: float = 0.0           # ... the range seen on it
    hi: float = 0.0
    tasks: tuple = ()         # the tasks compared
    n: int = 0                # the explanations compared

    def offsets(self):
        """Its offsets, the free axis swept every SWEEP at most, both ends of the range seen included, highest first."""
        if self.free is None:
            return [self.rel.copy()]
        out = []
        for v in np.linspace(self.hi, self.lo, int(np.ceil((self.hi - self.lo) / SWEEP - 1e-9)) + 1):
            r = self.rel.copy(); r[self.free] = v; out.append(r)
        return out

    def describe(self):
        at = ", ".join(f"{AXES[a]} " + ("free in [%+.3f, %+.3f]" % (self.lo, self.hi) if a == self.free else
                                        "%+.3f" % self.rel[a]) for a in range(3))
        return f"the goal {self.goal} the {self.kind}, the thing {self.thing} it: {at} m " \
               f"(from {', '.join(self.tasks)}; {self.n} explanations)"


def induce(explanations, agree=AGREE):
    """Schemas, by comparing explanations (see the module's docstring), the best supported first (the most tasks, then
    the most explanations). Within a skeleton, explanations are joined the closest first: first those that agree on
    every axis, then those that agree on all but one; what comes from one task alone is dropped."""
    groups = {}
    for ex in explanations:
        if ex.kind == "start":                                         # a relation to nothing seen: nothing to map
            continue
        groups.setdefault((ex.kind, stance(ex.thing_rel, ex.thing_over), stance(ex.rel, ex.over)), []).append(ex)
    out = []
    for (kind, thing, goal), exs in groups.items():
        cl = [[e] for e in exs]
        for allow in (0, 1):                                           # alike on every axis first, then on all but one
            while True:
                best = None
                for a in range(len(cl)):
                    for b in range(a + 1, len(cl)):
                        R = np.stack([e.rel for e in cl[a] + cl[b]]); spread = R.max(0) - R.min(0)
                        wide = spread > agree
                        if wide.sum() <= allow and (best is None or spread[~wide].max() < best[0]):
                            best = (float(spread[~wide].max()), a, b)
                if best is None:
                    break
                cl[best[1]] += cl.pop(best[2])
        for c in cl:
            tasks = sorted({task_of(e) for e in c})
            if len(tasks) < 2:                                         # one task alone: nothing was compared
                continue
            R = np.stack([e.rel for e in c]); spread = R.max(0) - R.min(0)
            free = int(np.argmax(spread)) if spread.max() > agree else None
            lo, hi = (float(R[:, free].min()), float(R[:, free].max())) if free is not None else (0.0, 0.0)
            out.append(Schema(kind, thing, goal, R.mean(0), free, lo, hi, tuple(tasks), len(c)))
    return sorted(out, key=lambda s: (-len(s.tasks), -s.n))


def schema_places(sc, schemas, lesion=False, key=(), apart=APART):
    """Where the schemas put the goal in a new scene (see the module's docstring): [(place, schema, structure)], the
    best supported schema first; of its bindings, the structure nearest the thing first; each swept highest first.
    Places out of the reach seen, or below the table's top, are left out. lesion: as many places, tried in the same
    order, each drawn at random in reach (REACH), bound to no structure (None) and none where a bound place is; drawn
    the same way every time in the same scene (key: the scene, as MU knows it) by the same schema."""
    from step1.external.mw_see import LO, HI
    out, js = [], []
    for j, sch in enumerate(schemas):
        bound = [s for s in sc.structures if s.kind == sch.kind and stance(*sc.relation(sc.start, s)) == sch.thing]
        for s in sorted(bound, key=lambda s_: float(np.min(np.linalg.norm(s_.cells - sc.start[None, :2], axis=1)))):
            for rel in sch.offsets():
                p = _place(sc, s, rel)
                if LO[0] <= p[0] <= HI[0] and LO[1] <= p[1] <= HI[1] and p[2] >= FLOOR and \
                        all(np.linalg.norm(p - q) > apart for q, _, _ in out):
                    out.append((p, sch, s)); js.append(j)
    if not lesion:
        return out
    rngs, drawn = {}, []                                               # the same tries, at places drawn at random
    for (_, sch, _), j in zip(out, js):
        rng = rngs.setdefault(j, np.random.default_rng([int(round(100 * float(v))) % 2 ** 32 for v in key] + [j]))
        while True:
            q = rng.uniform(*REACH)
            if all(np.linalg.norm(q - p) > apart for p, _, _ in out + drawn):
                break
        drawn.append((q, sch, None))
    return drawn
