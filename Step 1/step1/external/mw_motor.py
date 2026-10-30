"""How MU does what its verbs say, learned in play by felt trial and error (OBS 5.190). MU is Dawit Chun's idea.

  how = Motor()                                         # the mind's, for life
  th = how.babble(x, verb, rng)                         # in play: a new way, or one near the best felt so far
  th = how.choose(x, verb, rng, remembered=[...])       # in a task: the way that feels best here (the gut)
  ex = Executor(sentence, binding, theta=th, frame=frame(p, body))
  how.feel(x, verb, th, value, weight)                  # after the try: how it went
  x = situation(felt_x, seen, k, body)                  # a thing as MU sees it, and the try's felt situation

**Innate, as in an infant:** the grammar of contact events (reach, close the hand on what both pads touch, carry what
is held, let go: Johansson & Flanagan 2009), and the felt events that end a verb (it was dropped, it would not go, the
coming knocked it the wrong way).

**Learned:** how to do each verb on each kind of thing, in the body's terms at the thing (toward the arm's root, to its
side, up):
- grasp (before carry, carry over): where the pads close against the thing's point, and how high above that the hand
  comes before going down;
- press: which side the hand comes from (eight around the way the thing must go, from below, from above), how far
  from the thing it starts, how high against the thing's point it pushes, and how high it travels over things on its
  way there;
- carry over: how high over the goal the thing is carried across.

Before play nothing is known. The parameters are drawn from wide ranges: a reach lands within a few centimetres of
the thing, and any side, height and clearance may be tried. None of the ranges is centred on what the designed verbs
used. Every try is felt: where it lies (the thing as seen, the way it had to go, the verb, the parameters) and how it
went.

**Babbling, then refining (play).** A way at random, or one near the way that has felt best on things like this, a
little changed (Thorndike's trial and error; motor babbling: von Hofsten 2004).

**Choosing (a task).** Candidates are the ways remembered with the stories analogy recalls, the ways that went best
on things like this, and a few new ones. The gut picks the one that feels best; a way that failed here is felt
MARK times as strongly (a somatic marker), so the next try is done differently. Lesioned (MU_LESION=gut), MU takes
the way of the best recalled story, or a new one at random.
"""
from __future__ import annotations

import math

import numpy as np

from step1.external.mu_gut import Gut

OFF = 0.03            # a grasp's pads close within this of the thing's point, each way (m)
OFF_Z = (-0.02, 0.04)  # ... and this low or high against it (m); with MU_GRASP_HIGH=1 up to a hand's length above
if __import__("os").environ.get("MU_GRASP_HIGH", "0") == "1":   # it (OBS 5.245: a thing may be held well above
    OFF_Z = (-0.02, 0.10)                                       # the point it is seen at, as a lid by its handle)
SEEN = __import__("os").environ.get("MU_GRASP_SEEN", "0") == "1"   # OBS 5.248: a grasp may close as high as the
OFF_Z_MAX = 0.10      # thing's top as seen closely (mw_see.SeenMap.top), at most a hand's length above its point
CLEAR = (0.02, 0.12)  # the hand comes this high over the grasp point, or over things on a press's way (m)
STAND = (0.01, 0.07)  # a press starts this far from the thing (m)
DZ = (-0.03, 0.04)    # ... this high against the thing's point (m)
LIFT = (0.02, 0.14)   # a thing carried over goes this high over the goal (m)
SIDES = 10            # a press comes from one of 8 sides around the way, from below (8), or from above (9)
EXPLORE = 0.35        # in play: the share of tries that are new ways rather than refinements
SPREAD = 0.3          # a refinement changes each parameter by this share of its range (s.d.)
BANDWIDTH = 0.5       # the motor gut's felt space: ways this far apart feel alike
GRASPS = ("carry", "carry_over", "carry_around")
import os as _os
ANALOGY = _os.environ.get("MU_MOTOR_ANALOGY", "0") == "1"   # when nothing that looks like this thing has been felt,
                             # how to act comes from things alike in structure (what they are, the way, the verb),
                             # whatever their shape: the relational shift (IDEA.md; Gentner 1988), OBS 5.210
SIDE3D = _os.environ.get("MU_SIDE3D", "0") == "1"   # a press's "behind" is away from the way in 3D (a thing pushed up is
                             # pressed from below), as the designed press; else away from its way on the table (OBS 5.210)
STRUCT = 12                  # the situation's structural part: kinds (5), the way (3), the verb (4); then its shape (3)
UNFELT = 0.5                 # ... felt mass below this near the thing as it looks: nothing alike has been felt
MPARTS = int(_os.environ.get("MU_MOTOR_PARTS", "0") or 0)   # the motor gut also learns what each part of a
                             # way does (OBS 5.241; CausalWorld's MU_GRIP_PARTS=2 for the Sawyer): each part's felt
                             # value near this situation, and new ways proposed by it. 0: drawn blind
MP_BINS = 6                  # each continuous part's range in this many bins
MP_PRIOR = 2.0               # a part's value shrunk to the mean of the tries near, as if this many more
MP_BONUS = 0.3               # a part little tried near is worth this much more (falling as 1/sqrt(1 + tries))
MP_DRAWS = 64                # ways drawn for each one proposed (the best by the parts' value)
MP_FLOOR = 0.05              # a try on a thing unlike this one still counts this much (what holds for most
                             # things: transfer)


def side_vector(j):
    """Side j in the press's own terms: (behind, across, up), behind meaning away from where the thing must go."""
    if j == 8:
        return np.array([0.0, 0.0, -1.0])
    if j == 9:
        return np.array([0.0, 0.0, 1.0])
    a = 2 * math.pi * j / 8
    return np.array([math.cos(a), math.sin(a), 0.0])


def side_world(j, d):
    """Side j as a world direction (unit), for a thing that must go the way d."""
    v = side_vector(j)
    if j >= 8:
        return v
    if j == 0 and SIDE3D:                                                # behind, in 3D
        n = np.linalg.norm(d)
        return -np.asarray(d, float) / n if n > 1e-6 else np.array([0.0, -1.0, 0.0])
    b = -np.array([d[0], d[1], 0.0]); n = np.linalg.norm(b)
    b = b / n if n > 1e-6 else np.array([0.0, -1.0, 0.0])               # (straight up or down: behind is toward me)
    c = np.array([-b[1], b[0], 0.0])
    return v[0] * b + v[1] * c


def frame(p, body):
    """The body's directions at p: toward the arm's root (on the table), to its side, up."""
    t = np.asarray(body, float) - np.asarray(p, float); t[2] = 0.0
    t = t / max(np.linalg.norm(t), 1e-9)
    return np.stack([t, np.array([-t[1], t[0], 0.0]), np.array([0.0, 0.0, 1.0])])


def features(verb, th):
    """Where a way of doing `verb` lies in the felt space (10,)."""
    f = np.zeros(10)
    if th is None:
        return f
    if verb in GRASPS:
        f[0:3] = np.asarray(th["off"], float) / OFF; f[3] = th["clear"] / 0.05
        if verb == "carry_over":
            f[9] = th["lift"] / 0.05
    elif verb == "press":
        f[4:7] = side_vector(th["side"]) * 1.5; f[7] = th["stand"] / 0.03; f[8] = th["dz"] / 0.03
        f[3] = th["clear"] / 0.05
    return f


VERBS = ("press", "carry", "carry_over", "carry_around")


SEEN_AFTER = int(__import__("os").environ.get("MU_GRASP_SEEN_AFTER", "0") or 0)   # OBS 5.251: look higher only
                       # after this many grasps of a thing in the task, fewer than half of them held (0: at once)


def widen_now(tally, after=None):
    """Whether a hand may now look higher on a thing (MU_GRASP_SEEN_AFTER): tally = [grasps tried on it in this task,
    how many held, widened already]. Holding low has failed when `after` grasps or more were tried and fewer than half
    held; once widened it stays so in the task (a hold found higher is then refined, not clipped back)."""
    after = SEEN_AFTER if after is None else after
    if after <= 0:
        return True
    n, held, wide = tally
    return bool(wide) or (n >= after and held < 0.5 * n)


def grasp_top(seen, k):
    """How high above thing k's point a hand may close (MU_GRASP_SEEN): up to the top of it as seen closely from
    above (a lid by its handle), at least as high as before, at most a hand's length. None: as before (off, or
    nothing seen)."""
    if not SEEN or seen is None or not hasattr(seen, "top"):
        return None
    t = seen.top(k)
    if t is None:
        return None
    return float(np.clip(t - float(seen.thing(k)[0][2]), OFF_Z[1], OFF_Z_MAX))


def situation(kinds, way, verb, seen, k, body):
    """A try's felt situation for the motor gut: what the thing is (its kinds), the way it must go (in the body's
    terms, at half weight: how to take hold of a thing hardly depends on it), the verb, and the thing as seen from
    above: how far it reaches toward the arm and across, and how high it stands. Not the goal's relations: how to take
    hold of a thing is the same wherever it is taken."""
    x = np.concatenate([np.asarray(kinds, float), 0.5 * np.asarray(way, float), [float(verb == v) for v in VERBS]])
    if seen is None:
        return np.concatenate([x, np.zeros(3)])
    start, under, foot = seen.thing(k); F = frame(start, body)
    ext = [float(np.ptp(foot @ F[0][:2])) if len(foot) > 1 else 0.0, float(np.ptp(foot @ F[1][:2])) if len(foot) > 1
           else 0.0, max(float(start[2]) - under, 0.0)]
    return np.concatenate([x, np.asarray(ext) / 0.05])


def motor_value(verb, ex, disp, d, prog=0.0):
    """How a motor act went, felt by its contact events (IDEA.md: manipulation is a sentence of contact events), not by
    whether the task was done (that is the verb's and the story's): in [-1, 1].
    - coming to the thing knocked it the wrong way: -1;
    - a press: it never touched the thing (it missed, or slipped past): -1; it touched it: as much as the thing gave
      the way it was pressed (0 when the thing does not go that way: not the way's fault);
    - a grasp: the pads never closed on it: -1; closed, then lost it: 0; held: 0.5, up to 1 as it went where it was
      carried."""
    ev = ex.events[0]
    if any(e.endswith("bumped") for e in ev):
        return -1.0
    if verb == "press":
        if not ex.touched[0]:
            return -1.0
        return float(np.clip(float(np.asarray(disp) @ np.asarray(d)) / 0.03, 0.0, 1.0))
    if "grasp done" not in ev:
        return -1.0
    if any(e.endswith("dropped") or e.endswith("slipped") for e in ev):
        return 0.0
    return 0.5 + 0.5 * float(np.clip(prog, 0.0, 1.0))


class Motor:
    def __init__(self):
        self.gut = Gut(bandwidth=BANDWIDTH, cap=60000)
        self.tried = []                    # (situation, verb, way, felt value)

    def __getstate__(self):
        d = dict(self.__dict__); d.pop("_mparts", None)               # (saved and copied without the parts' cache)
        return d

    def __len__(self):
        return len(self.tried)

    @staticmethod
    def sample(verb, rng, hi=None):
        """A new way of doing `verb`, from the wide ranges (hi: how high above the thing's point a hand may close,
        grasp_top; None: OFF_Z's)."""
        u = lambda r: float(rng.uniform(*r))
        if verb in GRASPS:
            oz = OFF_Z if hi is None else (OFF_Z[0], hi)
            th = dict(off=np.array([rng.uniform(-OFF, OFF), rng.uniform(-OFF, OFF), u(oz)]), clear=u(CLEAR))
            if verb == "carry_over":
                th["lift"] = u(LIFT)
            return th
        if verb == "press":
            return dict(side=int(rng.integers(SIDES)), stand=u(STAND), dz=u(DZ), clear=u(CLEAR))
        return None

    @staticmethod
    def perturb(verb, th, rng, s=SPREAD, hi=None):
        """A way near th: each parameter changed a little (a press's side, now and then, to a neighbour); hi as in
        sample."""
        th = {k_: (v.copy() if isinstance(v, np.ndarray) else v) for k_, v in th.items()}
        cl = lambda v, r: float(np.clip(v + rng.normal(0, s * (r[1] - r[0])), *r))
        if verb in GRASPS:
            th["off"] = np.array([np.clip(th["off"][0] + rng.normal(0, s * 2 * OFF), -OFF, OFF),
                                  np.clip(th["off"][1] + rng.normal(0, s * 2 * OFF), -OFF, OFF),
                                  cl(th["off"][2], OFF_Z if hi is None else (OFF_Z[0], max(hi, OFF_Z[1])))])
            th["clear"] = cl(th["clear"], CLEAR)
            if verb == "carry_over":
                th["lift"] = cl(th.get("lift", np.mean(LIFT)), LIFT)
        elif verb == "press":
            if th["side"] < 8 and rng.random() < s:
                th["side"] = int((th["side"] + rng.choice([-1, 1])) % 8)
            th["stand"] = cl(th["stand"], STAND); th["dz"] = cl(th["dz"], DZ); th["clear"] = cl(th["clear"], CLEAR)
        return th

    def _x(self, x, verb, th):
        return np.concatenate([np.asarray(x, float), features(verb, th)])

    def best_near(self, x, verb, n=4, structure=False):
        """The ways that went best on things like this (situation x), best first; with structure, things alike in
        what they are, the way and the verb, whatever they look like."""
        if not self.tried:
            return []
        rows = [(s_, th, v) for s_, vb, th, v in self.tried if vb == verb and v > 0]
        if not rows:
            return []
        S = np.stack([r[0] for r in rows]); x = np.asarray(x, float)
        if S.shape[1] != len(x):
            return []
        dims = slice(0, STRUCT) if structure else slice(None)
        w = np.exp(-((S[:, dims] - x[None, dims]) ** 2).sum(1) / (2 * BANDWIDTH ** 2)) * np.array([r[2] for r in rows])
        order = np.argsort(-w)[:n]
        return [rows[j][1] for j in order if w[j] > 1e-3]

    @staticmethod
    def parts(verb, th):
        """Which bin of each part a way falls in (MU_MOTOR_PARTS): for a grasp, where the pads close against the
        thing's point (each way, and how far from it across), how high the hand comes over it, and (carry over) how
        high the thing goes over the goal; for a press, its side, how far it stands, how high it pushes and travels."""
        B = MP_BINS
        def b(v, r, k):
            return k + int(np.clip((float(v) - r[0]) / (r[1] - r[0]) * B, 0, B - 1))
        if verb in GRASPS:
            o = np.asarray(th["off"], float)
            if SEEN:                                   # (the height's bins as wide as OFF_Z's, over the whole reach)
                hz = (OFF_Z[0], OFF_Z_MAX); nz = int(round(B * (hz[1] - hz[0]) / (OFF_Z[1] - OFF_Z[0])))
                z = 2 * B + int(np.clip((float(o[2]) - hz[0]) / (hz[1] - hz[0]) * nz, 0, nz - 1))
                return [b(o[0], (-OFF, OFF), 0), b(o[1], (-OFF, OFF), B), z,
                        b(math.hypot(o[0], o[1]), (0.0, OFF * math.sqrt(2)), 2 * B + nz),
                        b(th["clear"], CLEAR, 3 * B + nz), b(th.get("lift", LIFT[0]), LIFT, 4 * B + nz)]
            return [b(o[0], (-OFF, OFF), 0), b(o[1], (-OFF, OFF), B), b(o[2], OFF_Z, 2 * B),
                    b(math.hypot(o[0], o[1]), (0.0, OFF * math.sqrt(2)), 3 * B), b(th["clear"], CLEAR, 4 * B),
                    b(th.get("lift", LIFT[0]), LIFT, 5 * B)]
        if verb == "press":
            return [int(th["side"]), b(th["stand"], STAND, SIDES), b(th["dz"], DZ, SIDES + B),
                    b(th["clear"], CLEAR, SIDES + 2 * B)]
        return []

    def _rows(self, verb):
        """A verb's tries as arrays (situations, each part's bin, felt values), grown with each try (made again from
        the start once old tries were let go)."""
        cache = getattr(self, "_mparts", None)
        if cache is None or cache["n"] > len(self.tried) or (self.tried and cache["first"] is not self.tried[0]):
            cache = self._mparts = dict(n=0, first=self.tried[0] if self.tried else None, rows={})
        for x_, vb, th, v in self.tried[cache["n"]:]:
            J = self.parts(vb, th)
            if J:
                cache["rows"].setdefault(vb, []).append((np.asarray(x_, float), J, float(v)))
        cache["n"] = len(self.tried)
        rows = cache["rows"].get(verb, [])
        if not rows:
            return None
        key = ("arr", verb)
        if cache.get(key, (0,))[0] != len(rows):
            cache[key] = (len(rows), np.stack([r[0] for r in rows]), np.array([r[1] for r in rows]),
                          np.array([r[2] for r in rows]))
        return cache[key][1:]

    def parts_value(self, x, verb, ths, bonus=MP_BONUS):
        """How good each way should be here by what its parts have felt like on things like this one (each try
        weighed by how alike its situation is, at least MP_FLOOR), and how much it would teach."""
        R = self._rows(verb); J = np.array([self.parts(verb, th) for th in ths])
        if R is None or not J.size:
            return np.zeros(len(ths))
        X, JJ, V = R; x = np.asarray(x, float)
        if X.shape[1] != len(x):
            return np.zeros(len(ths))
        w = np.maximum(np.exp(-((X - x[None]) ** 2).sum(1) / (2 * BANDWIDTH ** 2)), MP_FLOOR)
        nb = int(max(JJ.max(), J.max())) + 1
        S = np.bincount(JJ.ravel(), weights=np.repeat(w * V, JJ.shape[1]), minlength=nb)
        N = np.bincount(JJ.ravel(), weights=np.repeat(w, JJ.shape[1]), minlength=nb)
        m = float((w * V).sum() / w.sum())
        val = (S + MP_PRIOR * m) / (N + MP_PRIOR) - m
        return val[J].sum(1) + bonus * (1.0 / np.sqrt(1.0 + N[J])).mean(1)

    def propose(self, x, verb, rng, k, make):
        """k ways made by `make(rng)`, each the best of MP_DRAWS drawn by the parts' value here, best first."""
        out = []
        for _ in range(k):
            c = [make(rng) for _ in range(MP_DRAWS)]
            sc = self.parts_value(x, verb, c); j = int(np.argmax(sc)); out.append((sc[j], c[j]))
        return [th for _, th in sorted(out, key=lambda t: -t[0])]

    def babble(self, x, verb, rng, explore=EXPLORE, hi=None):
        """In play: a new way, or one near a way that has felt best on things like this (MU_MOTOR_PARTS: each the
        best of MP_DRAWS by the parts' value)."""
        best = self.best_near(x, verb, n=3)
        if not best or rng.random() < explore:
            return self.propose(x, verb, rng, 1, lambda r: self.sample(verb, r, hi=hi))[0] if MPARTS and self.tried \
                else self.sample(verb, rng, hi=hi)
        if MPARTS and self.tried:
            return self.propose(x, verb, rng, 1, lambda r: self.perturb(verb, best[int(r.integers(len(best)))], r,
                                                                          hi=hi))[0]
        return self.perturb(verb, best[int(rng.integers(len(best)))], rng, hi=hi)

    def value(self, x, verb, ths, structure=False, with_mass=False):
        """How each way feels here: the gut's value times its confidence, a bad feeling weighing MARK times. With
        structure, the situation's shape is left out (things alike in structure, whatever they look like)."""
        from step1.external.mu_mind import MARK
        X = np.stack([self._x(x, verb, th) for th in ths])
        if structure and self.gut.v:
            M, vv, ww = self.gut._arrays(); keep = np.r_[np.arange(STRUCT), np.arange(len(x), X.shape[1])]
            d2 = ((X[:, None, keep] - M[None][:, :, keep]) ** 2).sum(-1)
            k = ww[None] * np.exp(-d2 / (2 * self.gut.bw ** 2)); mass = k.sum(1)
            v = np.where(mass > 1e-9, (k * vv[None]).sum(1) / np.maximum(mass, 1e-12), 0.0)
        else:
            v, mass, _ = self.gut.value(X)
        near = np.minimum(mass, 1.0); out = np.where(v < 0, MARK * v * near, v * near)
        return (out, mass) if with_mass else out

    def choose(self, x, verb, rng, remembered=(), new=8, lesion=False, hi=None):
        """In a task: the way to do `verb` that feels best (see the module's docstring)."""
        remembered = [th for th in remembered if th is not None]
        if lesion:                                         # no felt values: the best recalled story's way, or new
            return remembered[0] if remembered else self.sample(verb, rng, hi=hi)
        cands = remembered + self.best_near(x, verb, n=4)
        fresh = (self.propose(x, verb, rng, new, lambda r: self.sample(verb, r, hi=hi)) if MPARTS and self.tried
                 else [self.sample(verb, rng, hi=hi) for _ in range(new)])   # (MU_MOTOR_PARTS: by their parts, best first)
        cands += [self.perturb(verb, c, rng, s=0.15, hi=hi) for c in cands[:2]] + fresh
        if not cands:
            return None
        score, mass = self.value(x, verb, cands, with_mass=True)
        if ANALOGY and float(np.max(mass)) < UNFELT:          # nothing that looks like it has been felt: by analogy,
            alike = self.best_near(x, verb, n=4, structure=True)   # what worked on things alike in structure
            cands = alike + [self.perturb(verb, c, rng, s=0.15, hi=hi) for c in alike[:2]] + cands
            score = self.value(x, verb, cands, structure=True)
        known = np.array([1e-6 * (len(cands) - j) for j in range(len(cands))])   # ties: remembered ways first
        return cands[int(np.argmax(score + known))]

    def feel(self, x, verb, th, v, w=1.0):
        """A try felt: its situation, the verb, the way, and how it went (v in [-1, 1])."""
        if th is None:
            return
        self.gut.write(self._x(x, verb, th), float(v), float(w)); self.tried.append((np.asarray(x, float), verb, th,
                                                                                       float(v)))
        if len(self.tried) > 60000:
            del self.tried[: len(self.tried) - 60000]
