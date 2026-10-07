"""MU-2 on MU-Bench (ADR-E48/E49, math/16): one-shot felt memory + analogy by appearance AND by feel + doubt + knowing
what it does not know (value of information) + imagining its own next attempts, choosing a grip for objects whose physics
vision cannot see. No reward function, no policy network, no gradient: every attempt is remembered with what it felt
like, and the next choice is made from that.

Memory: one record per attempt — the object's appearance, the grip force, and the outcome (held / slipped / broke) — and
per object what it FELT like: its still weight, felt whenever it was lifted (by a heft or by a grasp that held), and
whether the gentle heft could lift it.
Physics sense (innate, like a child's): breaking at force F means breaking at any larger force; holding at F means holding
at any larger force (until it breaks); slipping at F means slipping at any smaller force. For the object in hand these
are certain (it slipped at 7 N, so it will slip at 5 N); across objects they are evidence, weighted by similarity.
Analogy, two routes:
- by appearance, refined by feel: a look-alike's experience transfers, unless the two FEEL different (the full and the
  empty glass jar separate as soon as they are felt: M7);
- by essence: things that feel alike act alike even when they look nothing alike (a never-seen tomato, once felt, is
  light like an egg; a dumbbell, too heavy for the gentle heft, is like a brick). This route has a humble weight
  (`essence`, a quarter of a look-alike), because looking different is itself a reason for doubt.
Doubt: beliefs are Beta distributions over P(break) and P(hold) at each force.
Explore the reversible, fear the irreversible: a slip can be retried, so MU acts on a plausible draw of P(hold)
(posterior sampling); a break cannot be undone, so MU acts on an upper credible bound of P(break) (level `fear`). The less
it knows about how fragile a thing is, the gentler it grips; never-seen things are met gently without any novelty rule.
Doubt about the irreversible is what fear is here (percentile optimisation under parameter uncertainty, Delage & Mannor
2010; safe exploration avoids what cannot be undone, Moldovan & Abbeel 2012).
Imagination: MU values a grip by imagining the attempts it has left — hold now, or slip and know the object needs more
(a finite-horizon plan over its own outcomes). A slip is worth what can still be done after it, not a fixed constant.
Knowing what it does not know: a gentle heft (3 N, lift 3 cm, then held still) is chosen when its expected value of
information — how much better it could act after feeling the object — exceeds the heft's cost. Nothing tells MU to heft.
Value: a held object is the task done (1); every attempt and heft takes time (the same costs the RL baselines are trained
on); force costs a little effort; a break ends the chance (0). No designed break penalty.

v1 replaces v0 (frozen in `mu2_v0.py`) after the first box batch (OBS 5.49). v0 lost objects four ways:
1. its 5 N heft broke 29 of 127 glass jars (the body overshoots a command ~1.3x on light objects; glass breaks from 6 N);
2. it abandoned 27 full jars after re-trying forces that had already slipped (the object's own slip was one weighted vote,
   outvoted by dozens of look-alikes);
3. optimistic posterior draws of P(break) broke glass, eggs and the first tomatoes;
4. felt similarity could only separate look-alikes, never connect different-looking things that act alike.
"""
from __future__ import annotations

import numpy as np

try:
    from scipy.stats import beta as _beta_dist
except ImportError:                                   # pragma: no cover - scipy comes with scikit-learn on the box
    _beta_dist = None

FORCES = np.array([3.0, 5.0, 7.0, 10.0, 14.0, 20.0, 30.0])
PROBE = dict(force=3.0, speed=0.1, lift=0.03)        # a still, gentle heft: light things lift, heavy things slip
SUCCESS_LIFT = 0.7
EFFORT = 0.004                                        # bodily effort per newton of grip
ATTEMPT_COST, HEFT_COST = 0.05, 0.03                  # time an attempt / a heft takes (as for the RL baselines)
K_ATTEMPTS = 4


def outcome(felt: dict) -> str:
    if felt["broke"]:
        return "broke"
    return "held" if felt["lifted"] >= SUCCESS_LIFT else "slip"


def beta_upper(a, b, q, rng=None):
    """Upper credible bound: the q-quantile of Beta(a, b), elementwise."""
    if _beta_dist is not None:
        return _beta_dist.ppf(q, a, b)
    rng = rng or np.random.default_rng(0)
    return np.quantile(rng.beta(a, b, size=(4000,) + np.shape(a)), q, axis=0)


class MU2:
    """felt=False, probe=False gives the visual-analogy baseline (MAGIC / Robo-ABC / DINOBot style: transfer by looks),
    with everything else — physics sense, fear, imagination — the same."""

    def __init__(self, felt: bool = True, probe: bool = True, thompson: bool = True, fear: float | None = 0.9,
                 essence: float = 0.25, sigma_app: float = 0.12, sigma_load: float = 0.15, same_obj: float = 6.0,
                 K: int = K_ATTEMPTS, seed: int = 0):
        self.felt_sim, self.can_probe, self.thompson = felt, probe, thompson
        self.fear, self.essence = fear, (essence if felt else 0.0)
        self.sa, self.sl, self.same, self.K = sigma_app, sigma_load, same_obj, K
        self.rng = np.random.default_rng(seed)
        self.heft = dict(PROBE)                          # the heft this agent performs (run_mubench reads it)
        self._pi = int(np.argmin(np.abs(FORCES - self.heft["force"])))
        self.R = []                                      # records: dict(obj, app, F, out, probe)
        self.felt_of = {}                                # obj -> dict(load=kg|None, gentle=1|0|None)
        self._app_of = {}
        self.L_gentle = None                             # the heaviest thing the gentle heft has lifted (learned)
        self.obj = -1

    # ------------------------------------------------------------------ an object arrives
    def start_object(self, app: np.ndarray):
        self.obj += 1; self.app = np.asarray(app, float); self._app_of[self.obj] = self.app
        self.felt_of[self.obj] = dict(load=None, gentle=None)
        self.probed = False
        self.lo = 0.0                  # THIS object slipped at lo: it slips at every force <= lo (certain)
        self.safe = 0.0                # THIS object survived safe: it survives every force <= safe (certain)
        self.used = 0                  # attempts used on it

    # ------------------------------------------------------------------ similarity
    def _felt_sim(self, fa, fb):
        """How alike two objects FEEL (None if that is not known for both)."""
        if fa["load"] is not None and fb["load"] is not None:
            return float(np.exp(-(fa["load"] - fb["load"]) ** 2 / (2 * self.sl ** 2)))
        if fa["gentle"] is not None and fb["gentle"] is not None:
            return 1.0 if fa["gentle"] == fb["gentle"] else 0.05
        if self.L_gentle is not None:                    # one was too heavy for the gentle heft, the other was weighed
            for f, h in ((fa, fb), (fb, fa)):
                if f["gentle"] == 0 and f["load"] is None and h["load"] is not None:
                    return 1.0 if h["load"] > self.L_gentle else 0.05
        return None

    def _sim(self, r):
        if r["obj"] == self.obj:
            return self.same
        w = float(np.exp(-np.sum((self.app - r["app"]) ** 2) / (2 * self.sa ** 2)))
        if not self.felt_sim:
            return w
        g = self._felt_sim(self.felt_of[self.obj], self.felt_of[r["obj"]])
        if g is None:
            return w
        return max(w * g, self.essence * g)              # looks refined by feel, or feel alone (humbly)

    def _betas(self, like=None):
        """(7,) Beta parameters for break and hold at each force, from all similar experience (monotone physics sense).
        like=o: as if the current object were past object o (only o's and the current object's experience counts)."""
        ab, bb = np.full(len(FORCES), 0.5), np.full(len(FORCES), 0.5)
        ah, bh = np.full(len(FORCES), 0.5), np.full(len(FORCES), 0.5)
        for r in self.R:
            if like is not None:
                w = self.same if r["obj"] in (like, self.obj) else 0.0
            else:
                w = self._sim(r)
            if w < 1e-4:
                continue
            F = r["F"]
            if r["out"] == "broke":
                ab += w * (FORCES >= F)                       # broke at F -> breaks at any larger force
            else:
                bb += w * (FORCES <= F)                       # did not break at F -> safe at any smaller force
                if not r["probe"]:
                    if r["out"] == "held":
                        ah += w * (FORCES >= F)               # held at F -> holds at any larger force
                    else:
                        bh += w * (FORCES <= F)               # slipped at F -> slips at any smaller force
                elif r["out"] == "slip":
                    bh += w * (FORCES <= F)                   # slipped even at the gentle heft
        return ab, bb, ah, bh

    # ------------------------------------------------------------------ beliefs MU acts on
    def _probs(self, ab, bb, ah, bh, sample):
        """P(break), P(hold) at each force for the object in hand: fear for the irreversible, a draw (or the mean) for
        the reversible, the physics sense on top (monotone in force; certain for what this object already showed)."""
        if self.fear is not None:
            pb = beta_upper(ab, bb, self.fear, self.rng)
        else:
            pb = self.rng.beta(ab, bb) if sample else ab / (ab + bb)
        ph = self.rng.beta(ah, bh) if sample else ah / (ah + bh)
        pb, ph = np.maximum.accumulate(pb), np.maximum.accumulate(ph)
        pb = np.where(FORCES <= self.safe, 0.0, pb)
        ph = np.where(FORCES <= self.lo, 0.0, ph)
        return pb, ph

    def _imagine(self, pb, ph):
        """Value of each grip force now, imagining the attempts left: hold (1), break (0), or slip and go on knowing the
        object needs more than F. Finite-horizon dynamic programme over MU's own outcomes, conditioned on the physics
        sense. Forces at or below a slip are not options."""
        n = len(FORCES)
        j0 = int(np.searchsorted(FORCES, self.lo, side="right")) - 1
        memo = {}

        def q(i, j, k):
            b0 = pb[j] if j >= 0 else 0.0
            h0 = ph[j] if j >= 0 else 0.0
            pbc = float(np.clip((pb[i] - b0) / max(1.0 - b0, 1e-9), 0.0, 1.0))
            phc = float(np.clip((ph[i] - h0) / max(1.0 - h0, 1e-9), 0.0, 1.0))
            return (1 - pbc) * (phc + (1 - phc) * v(i, k - 1)) - ATTEMPT_COST - EFFORT * FORCES[i]

        def v(j, k):
            if k <= 0 or j >= n - 1:
                return 0.0
            if (j, k) not in memo:
                memo[(j, k)] = max(0.0, max(q(i, j, k) for i in range(j + 1, n)))
            return memo[(j, k)]

        Q = np.full(n, -np.inf)
        k_left = max(self.K - self.used, 1)
        for i in range(j0 + 1, n):
            Q[i] = q(i, j0, k_left)
        return Q

    def _state_value(self, like=None):
        ab, bb, ah, bh = self._betas(like)
        Q = self._imagine(*self._probs(ab, bb, ah, bh, sample=False))
        return float(max(0.0, np.max(Q))) if np.isfinite(Q).any() else 0.0

    def _voi(self):
        """Value of feeling the object first = the expected value of knowing WHICH past object this one is really like.
        MU imagines the object to be each similar-looking past object in turn and asks how much better it could act
        then. When looks agree with experience (every egg needed a gentle grip) this is ~0; when they contradict it (some
        of these jars needed 3 N, others 14 N) feeling first is worth it. Under total ignorance — nothing that looks like
        this was ever met — information is worth most: feel first."""
        now = self._state_value()
        objs = sorted({r["obj"] for r in self.R if r["obj"] != self.obj and not r["probe"]})
        ws, vals = [], []
        for o in objs:
            w = np.exp(-np.sum((self.app - self._app_of[o]) ** 2) / (2 * self.sa ** 2))
            if w > 0.05:
                ws.append(w); vals.append(self._state_value(like=o))
        if not ws:
            return np.inf
        ws = np.array(ws) / np.sum(ws)
        ab, bb, ah, bh = self._betas()
        pb, _ = self._probs(ab, bb, ah, bh, sample=False)
        return (1 - float(pb[self._pi])) * float(np.dot(ws, vals)) - now   # a heft can itself break what is fragile

    # ------------------------------------------------------------------ choose and learn
    def choose(self):
        """('probe', None) or ('grasp', F)."""
        if self.can_probe and not self.probed and self.felt_of[self.obj]["gentle"] is None:
            if self._voi() > HEFT_COST:
                return "probe", None
        ab, bb, ah, bh = self._betas()
        Q = self._imagine(*self._probs(ab, bb, ah, bh, sample=self.thompson))
        if not np.isfinite(Q).any():
            return "grasp", float(FORCES[-1])
        return "grasp", float(FORCES[int(np.argmax(Q))])

    def observe(self, kind: str, F, felt: dict):
        if kind == "probe":
            out = "broke" if felt["broke"] else ("held" if felt.get("airborne", felt["lifted"] >= 0.5) else "slip")
            Fv = self.heft["force"]; self.probed = True
        else:
            out = outcome(felt); Fv = F; self.used += 1
        self.R.append(dict(obj=self.obj, app=self.app, F=Fv, out=out, probe=(kind == "probe")))
        f = self.felt_of[self.obj]
        if out == "slip":
            self.lo = max(self.lo, Fv); self.safe = max(self.safe, Fv)
            if Fv >= self.heft["force"]:
                f["gentle"] = 0                                # too heavy (or slippery) for the gentle heft
        elif out == "held":
            self.safe = max(self.safe, Fv)
            if f["load"] is None:
                f["load"] = float(felt["heft"])                # the still weight, felt while holding it
            if Fv <= self.heft["force"]:
                f["gentle"] = 1
                self.L_gentle = f["load"] if self.L_gentle is None else max(self.L_gentle, f["load"])
        return out


class Oracle:
    """Knows the hidden physics: picks the gentlest force that holds without breaking (the ceiling)."""

    def __init__(self, env):
        self.env = env

    def start_object(self, app):
        if hasattr(self.env, "oracle_force"):                          # every MU-Bench task knows its own physics (OBS 5.65)
            self.F = float(self.env.oracle_force()); return
        o = self.env.obj
        need = 1.6 * o.mass * 9.81 / (2 * o.friction)                 # holding force, with the dynamic margin measured
        ok = FORCES[(FORCES >= need) & (FORCES * 1.2 < o.break_force)]
        self.F = float(ok[0]) if len(ok) else float(FORCES[np.argmin(np.abs(FORCES - need))])

    def choose(self):
        return "grasp", self.F

    def observe(self, kind, F, felt):
        return outcome(felt)


class Ladder:
    """Grip gently first and double the force after every slip (3 -> 7 -> 14 -> 30 N): the strategy RL² discovered by
    training (OBS 5.49), written down as a rule. Safe and eventually successful; first tries fail on heavy things."""

    def start_object(self, app):
        self.i = 0

    def choose(self):
        return "grasp", float(FORCES[self.i])

    def observe(self, kind, F, felt):
        out = outcome(felt)
        if out == "slip":
            self.i = int(np.searchsorted(FORCES, 2 * F)) if 2 * F <= FORCES[-1] else len(FORCES) - 1
        return out


class Fixed:
    def __init__(self, F):
        self.F = F

    def start_object(self, app):
        pass

    def choose(self):
        return "grasp", self.F

    def observe(self, kind, F, felt):
        return outcome(felt)
