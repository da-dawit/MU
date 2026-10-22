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
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EDGE = 0.8            # a region this wide is the table's edge, in every scene: not a structure (m)
NEAR = 0.15           # a goal this near a structure (in plan) stands against it (m)
SLIP = {("peg", "block"): 0.5, ("block", "peg"): 0.5, ("wall", "block"): 0.3, ("block", "wall"): 0.3}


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
