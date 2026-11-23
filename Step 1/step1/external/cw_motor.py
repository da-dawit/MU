"""How MU takes hold of a block with the TriFinger, learned by felt trial and error (stage 2 of CausalWorld; mw_motor's
pattern on the Sawyer, OBS 5.190). MU is Dawit Chun's idea.

  how = GripMotor()                                  # the mind's, for life
  th = how.babble(x, rng)                            # in play: a new grip, or one near the best felt so far
  th = how.choose(x, rng, remembered=[...])          # in a task: the grip that feels best here (the gut)
  g = realize(th, Reach(blk, home, others, tips), sub)   # the grip on this block: each finger's face, place, height
  how.feel(x, th, value)                             # after the try: how it went (grip_value)
  mind = GripMind(wm, hand, memory, E, motor=how, stories=..., gut=...)   # MU-3 with the gut, gripping as learned

**Innate, as in an infant** (MU-3, cw_think): the grammar of a lift, approach, close, lift, carry, lower, release, each
ended by a felt event (Johansson & Flanagan 2009). Also innate: a finger meets a face from its own side and never
goes through a solid (core knowledge: Spelke).

**Learned:** how to take hold, in the body's terms, never in the block's own frame:
- **which fingers:** the pinching pair (0-1, 0-2 or 1-2), and whether the third finger grips too, on the side face
  nearest it;
- **which faces:** the pair of opposite faces that best face the pinching fingers, or the other pair (a pinch turned a
  quarter);
- **where on each face:** along it, as a share of its half-width;
- **how high:** one height for the gripping fingers, from a fingertip's radius above the floor (for a resting 6.5 cm
  cube) to just under the top edge. MU-3's designed clip kept it within 0.2-0.5 of the half-height, because we, the
  designers, saw the block swing on a low pinch;
- **the squeeze:** how far past the faces the fingers press;
- **the rate:** how fast the block is first raised.
Before play nothing is known: every parameter is drawn from its whole range, none centred on what the designed grip
used.

**Felt** (`grip_value`, by the lift's own contact events, not by whether the task was done: that is the story's):
- the fingers never closed on it: -1;
- it dropped: -1;
- it slipped in the grip, or swung out of level: -0.5;
- held without slipping, but it would not come up: 0 (not the grip's fault: a block may be too heavy for any grip,
  and weight is invisible until felt; mw_motor: "not the way's fault");
- a level, held lift: +0.5, up to +1 as it went where it was carried.
A bad feeling weighs MARK times as much (a somatic marker), so a grip that failed here is not done again.

**Babbling, then refining.** In play (the first rounds of a life) every try is a grip babbled: new with chance
EXPLORE, else one near the best felt on blocks like this, a little changed (motor babbling: von Hofsten 2004). In the
life's tasks and at test the candidates are Motor.choose's:
- the grips remembered with the stories recall brings back, and play's felt lifts mapped onto the block by structure
  (at the height they were felt, no clip);
- the grips that went best on blocks like this, and two of them changed a little;
- NEW new ones.
**The gut chooses** (as Motor.choose does) where a grip has felt good here: its pick (the best felt value, ties to
the most felt, then the remembered) has felt mass of at least one try, where Motor.value's confidence is full, and
the moment is calm. Where nothing here has felt good yet, MU thinks: imagination tests the candidates, each carrying
its felt value, a bad one MARK times as strongly (mu_gut's two minds; Daw, Niv & Dayan 2005). Motor.choose would take
the first remembered grip or a new one at random there. Every try of the life is
felt; at test the motor gut is frozen. Lesioned (MU_LESION=gut): no felt value and no choice by the gut alone. The
candidates are then the remembered grips and new ones, and imagination decides.

**Showing how** (`GripParent`, mw_parent.MWParent.show_how's pattern). When the child calls after a failed try, the
parent's felt grips on situations like the child's are written into the child's motor gut, at the child's trust,
each once. The child then tries what worked for its parent, and avoids what failed it.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from step1.external import cw_think as TK
from step1.external import mu_mind as MM
from step1.external.cw_gut import GutMind, LifeParent, TRUST, NEAR
from step1.external.mu_gut import Gut

PAIRS = ((0, 1), (0, 2), (1, 2))   # the pinching fingers
LAT = (-0.8, 0.8)                  # where along a face (share of its half-width; a fingertip stays on it)
HFRAC = (-0.7, 0.95)               # how high (share of the half-height above the centre): floor to top edge
DEPTH = (0.002, 0.03)              # how far past the faces the fingers press (m)
RATE = (0.001, TK.STEP)            # how fast the block is first raised (m a step)
EXPLORE = 0.35                     # in play: the share of tries that are new grips rather than refinements
REFINE = os.environ.get("MU_GRIP_REFINE", "0") == "1"   # in play, before any grip has felt good on blocks
                                   # like this: refine the best felt so far among those that closed on the block
                                   # (OBS 5.228). 0: a new grip each time until one feels good
SPREAD = 0.3                       # a refinement changes each parameter by this share of its range (s.d.)
PARTS = int(os.environ.get("MU_GRIP_PARTS", "0") or 0)   # the motor gut also learns what each part of a grip does
                                   # (1: OBS 5.230; 2: OBS 5.231, by situation, each finger, 64 proposals)
                                   # (OBS 5.230): new grips are proposed by it, in play and in a task. 0: drawn blind
PART_BINS = 6                      # each continuous part's range in this many bins
PART_PRIOR = 2.0                   # a part's felt value is shrunk to the mean of all tries, as if this many more
PART_BONUS = 0.3                   # a part little tried is worth this much more (falling as 1/sqrt(1 + tries))
PART_DRAWS = 16                    # proposals drawn for each grip proposed (the best by the parts' value)
PART_DRAWS2 = 64                   # (MU_GRIP_PARTS=2: a grip near a face's middle among them 86% of the time)
BANDWIDTH = 0.5                    # the motor gut's felt space: grips this far apart feel alike
NEW = 8                            # new grips among a task's candidates
SURE = 1.0                         # felt mass at the gut's pick for it to choose alone (where its confidence is full)
CAP = 60000                        # tries remembered


def _yaw(blk):
    q = blk[6:10] / max(float(np.linalg.norm(blk[6:10])), 1e-8)
    return math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))


def situation(graph, block, sub, blk, others):
    """Where a try lies for the motor gut: what the block is (free, liftable, standing on another), whether its goal
    places it or holds it in the air, its size, and how many of its side faces something stands against (8,)."""
    kinds = [0.0, 0.0, 0.0]
    if graph is not None:
        kinds = [float(graph.has("free", block)), float(graph.has("liftable", block)),
                 float(any(graph.has("supports", j, block) for j in range(graph.n)))]
    size = np.log(np.maximum(np.asarray(blk[0:3], float), 1e-3)) / math.log(1.5)
    return np.asarray(kinds + [float(bool(sub.get("release", False)))] + list(size)
                      + [len(TK.blocked_faces(blk, others)) / 2.0], np.float64)


def features(th):
    """Where a grip lies in the felt space (11,): the fingers and faces (far apart when they differ), the place along
    each gripping finger's face, the height, the squeeze and the rate."""
    f = np.zeros(11)
    f[th["pair"]] = 1.5; f[3] = 1.5 * th["third"]; f[4] = 1.5 * th["axis"]
    grip = np.zeros(3, bool); grip[list(PAIRS[th["pair"]])] = True
    if th["third"]:
        grip[:] = True
    f[5:8] = np.where(grip, np.asarray(th["lat"], float), 0.0) / 0.4
    f[8], f[9], f[10] = th["h"] / 0.15, th["depth"] / 0.004, th["rate"] / 0.004
    return f


def _costs(blk, home):
    """How badly finger i meets face f from its own side: the angle between the face's outward normal and the bearing
    from the block to the finger's home (MU-3's mapping cost). (3, 4)."""
    yaw = _yaw(blk); bear = np.arctan2(home[:, 1] - blk[4], home[:, 0] - blk[3])
    return np.array([[abs(TK.wrap(yaw + f * math.pi / 2 - bear[i])) for f in range(4)] for i in range(3)])


def _pinch(cost, i, j):
    """The faces of the pinching fingers i, j on each pair of opposite faces (each finger the nearer face), the axes
    ordered natural first (the pair that best faces them). Returns [(axis, (face_i, face_j)), ...]."""
    out = []
    for a in (0, 1):
        f1, f2 = (a, a + 2) if cost[i, a] + cost[j, a + 2] <= cost[i, a + 2] + cost[j, a] else (a + 2, a)
        out.append((cost[i, f1] + cost[j, f2], a, (f1, f2)))
    out.sort(key=lambda r: r[0])
    return [(a, fs) for _, a, fs in out]


class Reach:
    """The hand at one block, worked out once per thought: how badly each finger meets each face from its own side,
    which faces something stands against, and which faces each finger can reach from its home, and from where it is
    now, without going through a wall (core knowledge, as MU-3's mapping: cw_think.map_grip)."""

    def __init__(self, blk, home, others, tips):
        self.cost = _costs(blk, home); self.blocked = TK.blocked_faces(blk, others)
        yaw = _yaw(blk)
        spot = lambda f: [blk[3] + math.cos(yaw + f * math.pi / 2) * (blk[f % 2] / 2 + TK.TIP_R + TK.CLEAR),
                          blk[4] + math.sin(yaw + f * math.pi / 2) * (blk[f % 2] / 2 + TK.TIP_R + TK.CLEAR), blk[5]]
        on_way = (np.concatenate([np.asarray(others)[:, :10], np.asarray(blk)[None, :10]], 0) if TK.REACH_SOLID else others)
        self.home_ok = np.array([[TK._reachable(home[n], spot(f), others) or (TK.REACH_SOLID and TK._clear_spot(spot(f), others))
                                  for f in range(4)] for n in range(3)])     # (MU_REACH_SOLID: down over a wall; the thing
        self.now_ok = np.array([[TK._reachable(tips[n], spot(f), on_way) for f in range(4)] for n in range(3)])   # itself


def realize(th, R, sub):
    """A grip in the body's terms made on this block (R: its Reach): each finger's face (block frame, -1 for a finger
    not gripping), place along it and height, and how high the hand reaches over before going down. None if a face it
    needs is against something, or a finger cannot reach its face without going through a wall."""
    i, j = PAIRS[th["pair"]]; k = 3 - i - j
    axis, (fi, fj) = _pinch(R.cost, i, j)[th["axis"]]
    face = np.full(3, -1); face[i], face[j] = fi, fj
    if th["third"]:
        face[k] = min(((axis + 1) % 4, (axis + 3) % 4), key=lambda f: R.cost[k, f])
    used = [(n, int(f)) for n, f in enumerate(face) if f >= 0]
    if any(f in R.blocked for _, f in used) or not all(R.home_ok[n, f] for n, f in used):
        return None
    direct = all(R.now_ok[n, f] for n, f in used)
    return dict(face=face, lat=np.where(face >= 0, np.asarray(th["lat"], float), 0.0), hfrac=np.full(3, float(th["h"])),
                safe_z=-1.0 if direct else float(sub["safe_z"]))


def theta_of(face, blk, home, ep):
    """A felt lift of play, mapped onto this block by structure (cw_think.map_grip's faces), as a grip in the body's
    terms: its pinching pair, whether a third finger grips, natural or turned faces, and the height, squeeze and rate it
    was felt with (no designed clip). None when the mapping holds no opposite pair."""
    use = [n for n in range(3) if face[n] >= 0]
    opp = [(a, b) for x, a in enumerate(use) for b in use[x + 1:] if (face[a] - face[b]) % 4 == 2]
    if not opp:
        return None
    i, j = opp[0]; k = 3 - i - j
    axes = [a for a, _ in _pinch(_costs(blk, home), i, j)]
    core = ep.essence()
    return dict(pair=PAIRS.index((i, j)), third=int(face[k] >= 0), axis=axes.index(int(face[i]) % 2), lat=np.zeros(3),
                h=float(np.clip(ep.hfrac[core].mean(), *HFRAC)), depth=float(np.clip(ep.depth, *DEPTH)),
                rate=float(np.clip(ep.rate, *RATE)), source=ep.source)


def grip_value(closed, dropped, troubled, rose, progress):
    """How a grip went, by the lift's contact events (the module's docstring), in [-1, 1]."""
    if not closed or dropped:
        return -1.0
    if troubled:
        return -0.5
    if not rose:
        return 0.0
    return 0.5 + 0.5 * float(np.clip(progress, 0.0, 1.0))


class GripMotor:
    """The motor gut for grips: felt instances (situation and grip, how it went) and the tries themselves."""

    def __init__(self):
        self.gut = Gut(bandwidth=BANDWIDTH, cap=CAP)
        self.tried = []                    # (situation, grip, felt value)

    def __getstate__(self):
        d = dict(self.__dict__); [d.pop(c, None) for c in ("_good", "_closed", "_parts", "_parts2")]   # (no caches)
        return d

    def __len__(self):
        return len(self.tried)

    @staticmethod
    def sample(rng):
        """A new grip, every parameter from its whole range."""
        u = lambda r: float(rng.uniform(*r))
        return dict(pair=int(rng.integers(3)), third=int(rng.integers(2)), axis=int(rng.integers(2)),
                    lat=rng.uniform(*LAT, 3), h=u(HFRAC), depth=u(DEPTH), rate=u(RATE))

    @staticmethod
    def perturb(th, rng, s=SPREAD):
        """A grip near th: each place, height, squeeze and rate changed a little; now and then the fingers or the faces."""
        cl = lambda v, r: float(np.clip(v + rng.normal(0, s * (r[1] - r[0])), *r))
        out = dict(th, lat=np.clip(np.asarray(th["lat"], float) + rng.normal(0, s * (LAT[1] - LAT[0]), 3), *LAT),
                   h=cl(th["h"], HFRAC), depth=cl(th["depth"], DEPTH), rate=cl(th["rate"], RATE))
        if rng.random() < s / 2:
            out["pair"] = int((th["pair"] + rng.integers(1, 3)) % 3)
        if rng.random() < s / 2:
            out["third"] = 1 - int(th["third"])
        if rng.random() < s / 2:
            out["axis"] = 1 - int(th["axis"])
        out.pop("source", None); out.pop("felt", None)
        return out

    def _x(self, x, th):
        return np.concatenate([np.asarray(x, float), features(th)])

    def _good_tries(self):
        """The tries that felt good, as arrays (situations, values, their places in `tried`), kept until the next try."""
        g = getattr(self, "_good", None)
        if g is None or g[3] != len(self.tried):
            j = np.array([i for i, t in enumerate(self.tried) if t[2] > 0], int)
            g = self._good = (np.stack([self.tried[i][0] for i in j]) if len(j) else np.zeros((0, 0)),
                              np.array([self.tried[i][2] for i in j]), j, len(self.tried))
        return g

    def best_near(self, x, n=4):
        """The grips that went best on blocks like this (situation x), best first."""
        S, v, j, _ = self._good_tries()
        if not len(j):
            return []
        w = np.exp(-((S - np.asarray(x, float)[None]) ** 2).sum(1) / (2 * BANDWIDTH ** 2)) * v
        order = np.argsort(-w, kind="stable")[:n]
        return [dict(self.tried[j[o]][1]) for o in order if w[o] > 1e-3]

    def _closed_tries(self):
        """The tries that closed on the block (felt above -1: it slipped, swung, held but would not come up, or went
        well), as arrays (situations, values, their places in `tried`), kept until the next try."""
        g = getattr(self, "_closed", None)
        if g is None or g[3] != len(self.tried):
            j = np.array([i for i, t in enumerate(self.tried) if t[2] > -1.0 + 1e-9], int)
            g = self._closed = (np.stack([self.tried[i][0] for i in j]) if len(j) else np.zeros((0, 0)),
                                np.array([self.tried[i][2] for i in j]), j, len(self.tried))
        return g

    def best_felt_near(self, x, n=3):
        """The grips that felt best so far on blocks like this among those that closed on it, best first: nearness
        times how much better than -1 each felt (a hill-climb from the least bad, OBS 5.228)."""
        S, v, j, _ = self._closed_tries()
        if not len(j):
            return []
        w = np.exp(-((S - np.asarray(x, float)[None]) ** 2).sum(1) / (2 * BANDWIDTH ** 2)) * (v + 1.0)
        order = np.argsort(-w, kind="stable")[:n]
        return [dict(self.tried[j[o]][1]) for o in order if w[o] > 1e-3]

    @staticmethod
    def parts(th):
        """Which bin of each part a grip falls in (7 indices into the parts' table): the pinching fingers, the third
        finger, the faces, how far from a face's middle the fingers are (the farthest), how high, the squeeze, the
        rate."""
        def b(v, r, k):
            return k + int(np.clip((v - r[0]) / (r[1] - r[0]) * PART_BINS, 0, PART_BINS - 1))
        off = 7
        return [int(th["pair"]), 3 + int(th["third"]), 5 + int(th["axis"]),
                b(float(np.abs(np.asarray(th["lat"], float)).max()), (0.0, LAT[1]), off),
                b(float(th["h"]), HFRAC, off + PART_BINS), b(float(th["depth"]), DEPTH, off + 2 * PART_BINS),
                b(float(th["rate"]), RATE, off + 3 * PART_BINS)]

    @staticmethod
    def parts2(th):
        """MU_GRIP_PARTS=2's parts (10 indices into 49 bins): as parts' (the farthest finger's distance from its
        face's middle among them: all fingers near the middle), and each finger's distance a part of its own too."""
        def b(v, r, k):
            return k + int(np.clip((v - r[0]) / (r[1] - r[0]) * PART_BINS, 0, PART_BINS - 1))
        lat = np.abs(np.asarray(th["lat"], float)); B = PART_BINS
        return [int(th["pair"]), 3 + int(th["third"]), 5 + int(th["axis"]), b(float(lat.max()), (0.0, LAT[1]), 7)] \
            + [b(float(lat[f]), (0.0, LAT[1]), 7 + (1 + f) * B) for f in range(3)] \
            + [b(float(th["h"]), HFRAC, 7 + 4 * B), b(float(th["depth"]), DEPTH, 7 + 5 * B), b(float(th["rate"]), RATE, 7 + 6 * B)]

    def _parts_table2(self):
        """MU_GRIP_PARTS=2's table: each part's sums and counts over all tries and for the two situations apart (the
        goal places the block: the motor situation's flag x[3]; or holds it in the air), grown with each try."""
        N = len(self.tried); g = getattr(self, "_parts2", None); nb = 7 + 7 * PART_BINS
        if g is None or g[2] > N or (N and g[3] is not self.tried[0]):
            g = [np.zeros((3, nb)), np.zeros((3, nb)), 0, None, np.zeros(3), np.zeros(3)]
        s_, n, k, _, tot, cnt = g
        for x, th, v in self.tried[k:]:
            key = 1 + int(float(x[3]) > 0.5)
            for j in self.parts2(th):
                s_[0, j] += v; n[0, j] += 1; s_[key, j] += v; n[key, j] += 1
            tot[0] += v; cnt[0] += 1; tot[key] += v; cnt[key] += 1
        self._parts2 = [s_, n, N, self.tried[0] if N else None, tot, cnt]
        return s_, n, tot, cnt

    def _parts_table(self):
        """Each part's felt value (its tries' mean, shrunk to all tries' mean by PART_PRIOR, less that mean) and how
        often it was tried. The sums grow with each new try (from the start again once old tries were let go)."""
        N = len(self.tried); g = getattr(self, "_parts", None)
        if g is None or g[2] > N or (N and g[3] is not self.tried[0]):
            g = [np.zeros(7 + 4 * PART_BINS), np.zeros(7 + 4 * PART_BINS), 0, None, 0.0]
        s_, n, k, _, tot = g
        for _, th, v in self.tried[k:]:
            for j in self.parts(th):
                s_[j] += v; n[j] += 1
            tot += v
        self._parts = [s_, n, N, self.tried[0] if N else None, tot]
        m = tot / N if N else 0.0
        return (s_ + PART_PRIOR * m) / (n + PART_PRIOR) - m, n

    def parts_value(self, ths, bonus=PART_BONUS, x=None):
        """How good each grip should be by what its parts have felt like (summed), and how much it would teach: a
        part little tried is worth `bonus` more (as 1/sqrt(1 + its tries)). MU_GRIP_PARTS=2: in situation x's own
        table (a placed block, or one held in the air), each part's value shrunk to its value over both."""
        if PARTS != 2:
            w, n = self._parts_table()
            J = np.array([self.parts(th) for th in ths])
            return w[J].sum(1) + bonus * (1.0 / np.sqrt(1.0 + n[J])).mean(1)
        s_, n, tot, cnt = self._parts_table2()
        m = tot[0] / max(cnt[0], 1.0); pooled = (s_[0] + PART_PRIOR * m) / (n[0] + PART_PRIOR)
        key = 0 if x is None else 1 + int(float(x[3]) > 0.5)
        w = (s_[key] + PART_PRIOR * pooled) / (n[key] + PART_PRIOR) - m if key else pooled - m
        J = np.array([self.parts2(th) for th in ths])
        return w[J].sum(1) + bonus * (1.0 / np.sqrt(1.0 + n[key][J])).mean(1)

    def propose(self, rng, k, make, x=None):
        """k proposals made by `make(rng)`, each the best of PART_DRAWS drawn (PART_DRAWS2 with MU_GRIP_PARTS=2), by
        the parts' value (in situation x)."""
        out = []; draws = PART_DRAWS2 if PARTS == 2 else PART_DRAWS
        for _ in range(k):
            c = [make(rng) for _ in range(draws)]
            out.append(c[int(np.argmax(self.parts_value(c, x=x)))])
        return out

    def babble(self, x, rng, explore=EXPLORE):
        """In play: a new grip, or one near a grip that has felt best on blocks like this (with REFINE, before any has
        felt good here: near the best felt so far among those that closed on the block)."""
        best = self.best_near(x, n=3)
        if not best and REFINE:
            best = self.best_felt_near(x, n=3)
        if not best or rng.random() < explore:
            return self.propose(rng, 1, self.sample, x)[0] if PARTS and self.tried else self.sample(rng)
        if PARTS and self.tried:
            return self.propose(rng, 1, lambda r: self.perturb(best[int(r.integers(len(best)))], r), x)[0]
        return self.perturb(best[int(rng.integers(len(best)))], rng)

    def value(self, x, ths, with_mass=False):
        """How each grip feels here: the gut's value times its confidence, a bad feeling weighing MARK times."""
        v, mass, _ = self.gut.value(np.stack([self._x(x, th) for th in ths]))
        near = np.minimum(mass, 1.0); out = np.where(v < 0, MM.MARK * v * near, v * near)
        return (out, mass) if with_mass else out

    def candidates(self, x, rng, remembered=(), new=NEW):
        """A task's candidate grips (Motor.choose's): the remembered, the best felt near and two of them changed a
        little, and new ones."""
        cands = [dict(th) for th in remembered if th is not None] + self.best_near(x, n=4)
        fresh = self.propose(rng, new, self.sample, x) if PARTS and self.tried else [self.sample(rng) for _ in range(new)]
        return cands + [self.perturb(c, rng, s=0.15) for c in cands[:2]] + fresh

    def choose(self, x, rng, remembered=(), new=NEW, lesion=False):
        """The grip that feels best here (as Motor.choose; lesioned, the first remembered, or a new one)."""
        remembered = [th for th in remembered if th is not None]
        if lesion:
            return remembered[0] if remembered else self.sample(rng)
        cands = self.candidates(x, rng, remembered, new)
        score = self.value(x, cands)
        return cands[int(np.argmax(score + 1e-6 * (len(cands) - np.arange(len(cands)))))]   # ties: remembered first

    def feel(self, x, th, v, w=1.0):
        """A try felt: its situation, the grip, and how it went (v in [-1, 1])."""
        th = {k_: (np.asarray(v_, float).copy() if k_ == "lat" else v_) for k_, v_ in th.items() if k_ not in ("source", "felt")}
        self.gut.write(self._x(x, th), float(v), float(w)); self.tried.append((np.asarray(x, float), th, float(v)))
        if len(self.tried) > CAP:
            del self.tried[: len(self.tried) - CAP]


# ------------------------------------------------------------------------------------- MU-3's thought, grips learned
class GripThinker(TK.Thinker):
    """MU-3's think with learned grips (in GripMind it sits under the stories and the gut): the candidates come from
    the motor gut instead of the felt lifts' designed variants; the rest of the thought is MU-3's (cw_think.Thinker.think,
    whose choosing is repeated here unchanged)."""

    def think(self, ob, worlds):
        mov, fix, gl, tips = ob["movable"], ob["fixed"], ob["goal"], ob["tips"]
        rows = []
        for w in worlds:
            sg = TK.subgoals(mov[w], gl[w], fix[w])
            if not sg:
                self.idle[w] = True; continue
            s = sg[0]; b = s["block"]; blk = mov[w, b]
            others = np.concatenate([fix[w][:, :10], np.delete(mov[w], b, 0)[:, :10]], 0)
            x = situation(getattr(self, "graph", [None] * self.E)[w], b, s, blk, others)
            ths = self._grips(w, s, x, blk, others)
            R = Reach(blk, self.home_np[w], others, tips[w])
            made = [(th, g) for th, g in ((th, realize(th, R, s)) for th in ths) if g is not None]
            if self.playing:                                          # play: one babbled grip it can make
                for _ in range(8):
                    if made:
                        break
                    th = self.motor.babble(x, self.rng); g = realize(th, R, s)
                    made = [(th, g)] if g is not None else []
                made = made[:1]
            if not made:
                self.idle[w] = True; continue
            if self.gut_off:
                mv, mass = np.zeros(len(made)), np.zeros(len(made))
            else:
                mv, mass = self.motor.value(x, [th for th, _ in made], with_mass=True)
            for (th, g), m_v, m_m in zip(made, mv, mass):
                marker = 0.5 * self.gut.get((w, b), {}).get(tuple(int(f) for f in g["face"]), 0.0)   # MU-3's drops
                rows.append((w, s, dict(face=g["face"], lat=g["lat"], hfrac=g["hfrac"], depth=float(th["depth"]),
                                        rate=float(th["rate"]), use=g["face"] >= 0, safe_z=g["safe_z"],
                                        valence=float(m_v) + th.get("felt", 0.0) - marker, source=th.get("source", "new"),
                                        grip=th, x=x, motor=float(m_v), motor_mass=float(m_m))))
                rows[-1][2]["valence"] += self._story_gut(w, s, rows[-1][2])
        if not rows:
            return
        P = self._plan([r[2] for r in rows], [r[1] for r in rows])
        ws = np.array([r[0] for r in rows])
        dist = np.zeros(len(rows)); unc = np.zeros(len(rows))
        fast = {} if self.playing else self._fast_choice(ws, rows)
        slow = np.array([w not in fast for w in ws])
        think = self.imagine_on and self.wm is not None and not self.playing
        if think:                                                     # MU-3's imagination, as in Thinker.think
            T = self.T
            speed, firm, risk = self._manner(ws)
            score = np.zeros(len(rows))
            Hs = np.array([self._tier(w)[2] for w in ws])
            for H in np.unique(Hs[slow]):
                j = np.flatnonzero((Hs == H) & slow); jt = torch.as_tensor(j, device=self.dev)
                Pj = TK.Plan(*[getattr(P, f)[jt] for f in TK.Plan.__dataclass_fields__])
                sub = lambda x_: None if x_ is None else T(x_[j])
                weigh = risk is not None and bool(np.any(risk[j] != 0))
                ih = self.imagine_hand if getattr(self, "imagine_hand", None) is not None else self.hand   # (OBS 5.283)
                out = TK.imagine(self.wm, ih, T(ob["movable"][ws[j]]), T(ob["fixed"][ws[j]]), T(ob["tips"][ws[j]]),
                                 self.home[torch.as_tensor(ws[j], device=self.dev)], Pj, H=int(H), speed=sub(speed),
                                 firm=sub(firm), load=T(self.load[ws[j]]) if self.hold_i > 0 else None, spread=weigh)
                d_, lifted = out[0], out[1]
                gut = torch.as_tensor([rows[k][2]["valence"] for k in j], device=self.dev)
                sc = d_ + 0.05 * (~lifted).float() - 0.02 * gut
                if weigh:
                    sc = sc + T(risk[j]) * out[3]
                    unc[j] = out[3].cpu().numpy()
                score[j] = sc.cpu().numpy(); dist[j] = d_.cpu().numpy()
                np.add.at(self.imagined, ws[j], int(H) * getattr(self.wm, "K", 1))
        else:
            score = -np.array([r[2]["valence"] for r in rows]) + self.rng.uniform(0, 1e-3, len(rows))
        self._taught(ws, rows, score, slow & bool(think))
        for w in np.unique(ws):
            i = fast[w] if w in fast else int(np.flatnonzero(ws == w)[np.argmin(score[ws == w])])
            self._adopt(w, P, i, ob)
            self.expect[w], self.unc[w] = dist[i], unc[i]
            self.chosen[w] = dict(rows[i][2], subgoal=rows[i][1])


class GripMind(GutMind, GripThinker):
    """MU-3 with lifelong stories, the gut and learned grips (the module's docstring). motor: the life's GripMotor;
    playing: every grip babbled (play) rather than chosen. frozen, lesion, parent: as GutMind's."""

    def __init__(self, wm, hand, memory, E, motor=None, playing=False, **kw):
        super().__init__(wm, hand, memory, E, **kw)
        self.motor = motor if motor is not None else GripMotor()
        self.playing = bool(playing)
        self.n_felt = self.n_how = self.n_motor_fast = 0; self.felt_v = []

    def reset(self, ob):
        super().reset(ob)
        self._finishing = False

    def _grips(self, w, s, x, blk, others):
        """The candidate grips for world w's block (the module's docstring)."""
        if self.playing:
            return [self.motor.babble(x, self.rng)]
        remembered = []
        for i in self.recalled[w]:                                    # as the good stories recalled were done
            st = self.stories.stories[i]
            if st.valence >= MM.GOOD and "grip" in st.info:
                remembered.append(dict(st.info["grip"], source=st.source))
        n_recall = self._tier(w)[0]                                   # play's felt lifts, mapped by structure
        for ep in self.memory.recall(blk[0:3], k=n_recall, temperature=self.temperature[w], task=getattr(self, "task", None)):
            face, cost = TK.map_grip(ep, blk, self.home_np[w], others, walls=others)
            th = theta_of(face, blk, self.home_np[w], ep) if np.isfinite(cost) else None
            if th is not None:
                th["felt"] = ep.valence()                             # how it felt in play, as MU-3 weighs it
                remembered.append(th)
        if self.gut_off:                                              # no felt knowledge: the remembered, and new
            return remembered + [self.motor.sample(self.rng) for _ in range(NEW)]
        return self.motor.candidates(x, self.rng, remembered)

    def _fast_choice(self, ws, rows):
        """The gut chooses alone where it can: first the motor gut (Motor.choose's pick, where it has felt good), then
        the gut of the tries' outcomes (mu_gut, where it is sure), each only when the moment is calm."""
        if self.gut_off:
            return super()._fast_choice(ws, rows)
        out = {}
        for w in np.unique(ws):
            idx = np.flatnonzero(ws == w)
            mv = np.array([rows[i][2]["motor"] for i in idx]); ms = np.array([rows[i][2]["motor_mass"] for i in idx])
            best = int(np.argmax(mv + 1e-6 * ms / (1 + ms) + 1e-9 * (len(idx) - np.arange(len(idx)))))   # ties: the
            if ms[best] >= SURE and mv[best] > 0 and self._calm(int(w)):             # most felt, then the remembered
                out[int(w)] = int(idx[best])
        self.n_motor_fast += len(out); self.n_fast += len(out)
        rest = np.array([i for i in range(len(rows)) if int(ws[i]) not in out], int)
        if len(rest):
            more = super()._fast_choice(ws[rest], [rows[i] for i in rest])
            out.update({w: int(rest[i]) for w, i in more.items()})
        return out

    def act(self, ob):
        out = super().act(ob)
        for w in range(self.E):                                       # how high this try's block has risen
            a = self.att[w]
            if a is not None:
                a["rise"] = max(a.get("rise", 0.0), float(ob["movable"][w, a["block"], 5] - float(self.rest_z[w])))
        return out

    def finish(self, ob):
        self._finishing = True
        super().finish(ob)
        self._finishing = False

    def _grip_felt(self, ob, w, a):
        """How the try's grip went (grip_value), or None for a try the episode's end cut short before it closed."""
        ev = self.events[w][a.get("ev0", 0):]
        closed = bool(a["phases"] & {TK.LIFT, TK.CARRY, TK.LOWER, TK.RELEASE})      # (DONE may be a stall's)
        if self._finishing and not closed:
            return None
        d1 = float(np.linalg.norm(ob["movable"][w, a["block"], 3:6] - a["goal"]))
        prog = 1.0 if d1 < 0.02 else (a["d0"] - d1) / max(a["d0"], 1e-6)
        return grip_value(closed, "drop" in ev, "slip" in ev or "tilt" in ev, a.get("rise", 0.0) > TK.LIFTOFF, prog)

    def _close(self, ob, w):
        """The try's grip felt and remembered (motor gut), its story written with the grip it was done with; a failed
        try's call answered, and with a parent who has learned its grips, shown how (GripParent.show_how)."""
        a, c = self.att[w], self.chosen[w]
        grip = c.get("grip") if c is not None else None
        if not self.frozen and a is not None and grip is not None:
            v = self._grip_felt(ob, w, a)
            if v is not None:
                self.motor.feel(c["x"], grip, v); self.n_felt += 1; self.felt_v.append(v)
        n0, calls0 = len(self.stories), self.n_calls
        super()._close(ob, w)
        if len(self.stories) > n0 and grip is not None:                 # the story remembers how it was done
            self.stories.stories[n0].info["grip"] = {k_: v_ for k_, v_ in grip.items() if k_ not in ("source", "felt")}
        if (self.n_calls > calls0 and self.parent is not None and self.present[w] and c is not None
                and hasattr(self.parent, "show_how")):
            self.n_how += self.parent.show_how(self, c["x"])


class GripParent(LifeParent):
    """A grown MU with learned grips teaching a child: LifeParent's showing and referencing, and showing how. Its
    felt grips on situations like the child's (kernel weight above `near`) are written into the child's motor gut at
    the child's trust, each once (mw_parent.MWParent.show_how's pattern). Its memory does not change while it teaches."""

    def __init__(self, stories, gut, motor, trust=TRUST, near=NEAR):
        super().__init__(stories, gut, trust=trust, near=near)
        self.motor, self.how_shared = motor, set()
        self._S = np.stack([t[0] for t in motor.tried]) if motor is not None and motor.tried else None

    def show_how(self, child, x):
        if self._S is None or x is None or getattr(child, "motor", None) is None:
            return 0
        k = np.exp(-((self._S - np.asarray(x, float)[None]) ** 2).sum(1) / (2 * BANDWIDTH ** 2))
        n = 0
        for j in np.flatnonzero(k > self.near):
            if int(j) in self.how_shared:
                continue
            self.how_shared.add(int(j)); xs, th, v = self.motor.tried[j]
            child.motor.feel(xs, th, v, self.trust); n += 1
        return n
