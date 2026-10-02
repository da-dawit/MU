"""MU-2 v2 on MU-Bench: CONCEPTS. MU forms kinds of things from felt experience, recognises which kind the object in hand
is — by looks first, then by every touch — and plans its grasps knowing that each outcome will tell it more.

Why (OBS 5.51). v1 pooled all experience with look-alike objects into one belief per force. Two failures followed:
- It believed in an "average jar" that does not exist. On a fresh jar it chose 5-7 N: too much for some glass jars
  (39 broke at 7-10 N), too little for full jars.
- It mis-read its own history. 14 N looked safe for jars only because it had used 14 N on FULL jars, and a single
  belief per force cannot say "it slipped at 5 N, so it is the heavy kind, so 14 N is safe".

Kinds (Anderson 1991, the rational model of categorisation; a Chinese-restaurant-process prior):
- When an object ends it joins the kind that best explains it, or founds a new kind. The evidence is its looks, its felt
  still weight, whether the gentle heft lifted it, and what happened at each force.
- Each kind keeps its own Beta beliefs on holding and breaking at each force, counted with the innate monotone physics
  sense: holding at F means holding above F; slipping at F means slipping below F; surviving F means safe below F;
  breaking at F means breaking above F.

The object in hand:
- MU holds a posterior over which kind it is: prior from looks (and the kind's size), times the likelihood of everything
  this object has done so far.
- A never-seen kind is an option too. What MU expects of it is humble: a broad prior, blended (weight `essence`) with
  the kinds it FEELS like once it has been felt — analogy by essence.
- Within the object, physics is certain (v1): no force at or below a slip, no break at or below a survived force.

Deciding:
- Imagination is a plan over its own remaining attempts. A slip at F rules out F, and it also moves the posterior
  toward the kinds that slip at F, so the next grip is chosen from what the slip taught.
- Fear of the irreversible (v1): for the decision, each kind's P(break) is its upper credible bound (level `fear`).
  Inference about which kind it is uses plain posterior means: fear shapes what MU does, not what it believes.
- The heft is chosen when the expected value after feeling the object (for each kind it might be, what the heft would
  show and how the plan would change) exceeds the value now by more than the heft's cost.
- Value is the RL baselines' objective: 1 if held, minus 0.05 per attempt and 0.03 per heft, and a little effort per newton.
"""
from __future__ import annotations

import numpy as np

from .mu2 import FORCES, PROBE, outcome, beta_upper, EFFORT, ATTEMPT_COST, HEFT_COST, K_ATTEMPTS

NF = len(FORCES)
C0 = float(np.exp(-4.5))            # density of "something new" in kernel units: a match closer than 3 sigma beats it


class _Kind:
    def __init__(self):
        self.n = 0; self.app = None; self.load_n = 0; self.load_sum = 0.0
        self.air = np.array([0.5, 0.5])                         # Beta counts: lifted by the gentle heft / not
        self.ab, self.bb = np.full(NF, 0.5), np.full(NF, 0.5)   # break at F: yes / no
        self.ah, self.bh = np.full(NF, 0.5), np.full(NF, 0.5)   # hold at F: yes / no

    @property
    def load(self):
        return self.load_sum / self.load_n if self.load_n else None

    def add(self, app, felt, records):
        self.app = app.copy() if self.app is None else (self.n * self.app + app) / (self.n + 1)
        self.n += 1
        if felt["load"] is not None:
            self.load_n += 1; self.load_sum += felt["load"]
        if felt["gentle"] is not None:
            self.air += (felt["gentle"], 1 - felt["gentle"])
        for F, out, probe in records:
            if out == "broke":
                self.ab += FORCES >= F
            else:
                self.bb += FORCES <= F
                if not probe and out == "held":
                    self.ah += FORCES >= F
                elif out == "slip":
                    self.bh += FORCES <= F


class MU2v2:
    def __init__(self, felt: bool = True, probe: bool = True, thompson: bool = True, fear: float | None = 0.9,
                 essence: float = 0.25, alpha: float = 1.0, sigma_app: float = 0.12, sigma_load: float = 0.15,
                 K: int = K_ATTEMPTS, seed: int = 0):
        self.felt_on, self.can_probe, self.thompson, self.fear = felt, probe, thompson, fear
        self.essence = essence if felt else 0.0
        self.alpha, self.sa, self.sl, self.K = alpha, sigma_app, sigma_load, K
        self.rng = np.random.default_rng(seed)
        self.heft = dict(PROBE)
        self._pi = int(np.argmin(np.abs(FORCES - self.heft["force"])))
        self.kinds: list[_Kind] = []

    # ------------------------------------------------------------------ an object arrives / leaves
    def start_object(self, app):
        self.app = np.asarray(app, float)
        self.felt = dict(load=None, gentle=None)
        self.rec = []                      # (F, out, probe) for this object
        self.probed = False; self.lo = 0.0; self.safe = 0.0; self.used = 0

    def end_object(self, success, attempts, probes):
        post = self._posterior(self.felt, self.rec, include_new=True, use_felt=self.felt_on)
        k = int(np.argmax(post))
        if k == len(self.kinds):
            self.kinds.append(_Kind())
        felt = self.felt if self.felt_on else dict(load=None, gentle=None)
        self.kinds[k].add(self.app, felt, self.rec)

    # ------------------------------------------------------------------ beliefs
    def _app_w(self, kind):
        return kind.n * float(np.exp(-np.sum((self.app - kind.app) ** 2) / (2 * self.sa ** 2)))

    def _means(self, kind):
        pb = np.maximum.accumulate(kind.ab / (kind.ab + kind.bb))
        ph = np.maximum.accumulate(kind.ah / (kind.ah + kind.bh))
        return pb, ph

    def _felt_lik(self, felt, kind):
        """Likelihood of what this object FELT like, if it were of `kind` (1 if nothing felt)."""
        L = 1.0
        if felt["gentle"] is not None:
            a = kind.air[0] / kind.air.sum()
            L *= a if felt["gentle"] == 1 else 1 - a
        if felt["load"] is not None:
            L *= float(np.exp(-(felt["load"] - kind.load) ** 2 / (2 * self.sl ** 2))) if kind.load is not None else C0
        return L

    def _outcome_lik(self, records, pb, ph):
        L = 1.0
        for F, out, probe in records:
            i = int(np.argmin(np.abs(FORCES - F)))
            if out == "broke":
                L *= pb[i]
            elif probe:
                L *= 1 - pb[i]                               # the heft's lift is scored by `gentle`, not here
            elif out == "held":
                L *= (1 - pb[i]) * ph[i]
            else:
                L *= (1 - pb[i]) * (1 - ph[i])
        return L

    def _new_kind_means(self, felt):
        """What a never-seen kind is expected to do: a broad prior, blended (weight `essence`) with the kinds this object
        FEELS like — things that feel alike act alike, however they look."""
        pb, ph = np.full(NF, 0.5), np.full(NF, 0.5)
        if not self.kinds or self.essence <= 0 or (felt["load"] is None and felt["gentle"] is None):
            return pb, ph
        w = np.array([k.n * self._felt_lik(felt, k) for k in self.kinds])
        if w.sum() <= 0:
            return pb, ph
        w /= w.sum()
        mb = sum(wi * self._means(k)[0] for wi, k in zip(w, self.kinds)); mh = sum(wi * self._means(k)[1] for wi, k in zip(w, self.kinds))
        return (1 - self.essence) * pb + self.essence * mb, (1 - self.essence) * ph + self.essence * mh

    def _posterior(self, felt, records, include_new=True, use_felt=True):
        """P(kind | looks, felt, outcomes) over the known kinds (+ a new kind)."""
        f = felt if use_felt else dict(load=None, gentle=None)
        w = []
        for k in self.kinds:
            pb, ph = self._means(k)
            w.append(self._app_w(k) * self._felt_lik(f, k) * self._outcome_lik(records, pb, ph))
        if include_new:
            pbn, phn = self._new_kind_means(f)
            Ln = (C0 if f["load"] is not None else 1.0) * (0.5 if f["gentle"] is not None else 1.0)
            w.append(self.alpha * C0 * Ln * self._outcome_lik(records, pbn, phn))
        w = np.array(w, float)
        return w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))

    def _decision_probs(self, felt, sample):
        """Per kind (+ new): P(break), P(hold) at each force as MU acts on them — fear (upper credible bound) for the
        irreversible, a posterior draw (or the mean) for the reversible; monotone; certain where this object has shown."""
        PB, PH = [], []
        for k in self.kinds:
            pb = beta_upper(k.ab, k.bb, self.fear, self.rng) if self.fear is not None else (
                self.rng.beta(k.ab, k.bb) if sample else k.ab / (k.ab + k.bb))
            ph = self.rng.beta(k.ah, k.bh) if sample else k.ah / (k.ah + k.bh)
            PB.append(pb); PH.append(ph)
        pbn, phn = self._new_kind_means(felt if self.felt_on else dict(load=None, gentle=None))
        if self.fear is not None:                                # a never-seen kind's fragility, feared like any other
            pbn = np.maximum(pbn, (1 - self.essence) * float(beta_upper(0.5, 0.5, self.fear)) + self.essence * pbn)
        PB.append(pbn); PH.append(phn)
        PB = np.maximum.accumulate(np.array(PB), axis=1); PH = np.maximum.accumulate(np.array(PH), axis=1)
        PB[:, FORCES <= self.safe] = 0.0; PH[:, FORCES <= self.lo] = 0.0
        return PB, PH

    # ------------------------------------------------------------------ imagination
    def _plan(self, post, PB, PH, lo, k_left):
        """Q value of each force now. A finite-horizon plan over this object's own outcomes; after an imagined slip at F
        the posterior over kinds moves toward the kinds that slip at F (physics: the slip also rules out every force <= F)."""
        j0 = int(np.searchsorted(FORCES, lo, side="right")) - 1
        memo = {}

        def surv(j):                                            # per kind: P(slip at F_j and no break), relative to j0
            if j <= j0:
                return np.ones(len(post))
            return (1 - PB[:, j]) * (1 - PH[:, j])

        def q(i, j, k):
            pj = post * surv(j); s = pj.sum()
            if s <= 0:
                return -np.inf
            pj = pj / s
            b0 = PB[:, j] if j >= 0 else 0.0; h0 = PH[:, j] if j >= 0 else 0.0
            pbc = np.clip((PB[:, i] - b0) / np.maximum(1 - b0, 1e-9), 0, 1)
            phc = np.clip((PH[:, i] - h0) / np.maximum(1 - h0, 1e-9), 0, 1)
            cont = v(i, k - 1)
            return float(np.dot(pj, (1 - pbc) * (phc + (1 - phc) * cont))) - ATTEMPT_COST - EFFORT * FORCES[i]

        def v(j, k):
            if k <= 0 or j >= NF - 1:
                return 0.0
            if (j, k) not in memo:
                memo[(j, k)] = max(0.0, max(q(i, j, k) for i in range(j + 1, NF)))
            return memo[(j, k)]

        Q = np.full(NF, -np.inf)
        for i in range(j0 + 1, NF):
            Q[i] = q(i, j0, k_left)
        return Q

    def _value_now(self, felt, records, lo, safe):
        saved = (self.felt, self.rec, self.lo, self.safe)
        self.felt, self.rec, self.lo, self.safe = felt, records, lo, safe
        try:
            post = self._posterior(felt, records, use_felt=self.felt_on)
            PB, PH = self._decision_probs(felt, sample=False)
            Q = self._plan(post, PB, PH, lo, max(self.K - self.used, 1))
            return float(max(0.0, np.max(Q))) if np.isfinite(Q).any() else 0.0
        finally:
            self.felt, self.rec, self.lo, self.safe = saved

    def _voi(self):
        """Expected value after feeling the object minus the value now. For each kind it might be: would the gentle heft
        lift it (and what would it weigh), and how would the plan change. A heft can itself break what is fragile."""
        now = self._value_now(self.felt, self.rec, self.lo, self.safe)
        post = self._posterior(self.felt, self.rec, use_felt=True)
        PBm = [self._means(k)[0] for k in self.kinds] + [self._new_kind_means(self.felt)[0]]
        exp_v = 0.0
        for idx, p in enumerate(post):
            if p < 1e-4:
                continue
            kind = self.kinds[idx] if idx < len(self.kinds) else None
            p_break = float(PBm[idx][self._pi]) if FORCES[self._pi] > self.safe else 0.0
            a = kind.air[0] / kind.air.sum() if kind is not None else 0.5
            v_air = self._value_now(dict(load=(kind.load if kind is not None and kind.load is not None else None), gentle=1),
                                    self.rec + [(self.heft["force"], "held", True)], self.lo, max(self.safe, self.heft["force"]))
            v_not = self._value_now(dict(load=None, gentle=0), self.rec + [(self.heft["force"], "slip", True)],
                                    max(self.lo, self.heft["force"]), max(self.safe, self.heft["force"]))
            exp_v += p * (1 - p_break) * (a * v_air + (1 - a) * v_not)
        return exp_v - now

    # ------------------------------------------------------------------ choose and learn
    def choose(self):
        if self.can_probe and not self.probed and self.felt["gentle"] is None and self.kinds:
            if self._voi() > HEFT_COST:
                return "probe", None
        post = self._posterior(self.felt, self.rec, use_felt=self.felt_on)
        PB, PH = self._decision_probs(self.felt, sample=self.thompson)
        Q = self._plan(post, PB, PH, self.lo, max(self.K - self.used, 1))
        if not np.isfinite(Q).any():
            return "grasp", float(FORCES[-1])
        return "grasp", float(FORCES[int(np.argmax(Q))])

    def observe(self, kind: str, F, felt: dict):
        if kind == "probe":
            out = "broke" if felt["broke"] else ("held" if felt.get("airborne", felt["lifted"] >= 0.5) else "slip")
            Fv = self.heft["force"]; self.probed = True
        else:
            out = outcome(felt); Fv = F; self.used += 1
        self.rec.append((Fv, out, kind == "probe"))
        if out == "slip":
            self.lo = max(self.lo, Fv); self.safe = max(self.safe, Fv)
            if Fv >= self.heft["force"]:
                self.felt["gentle"] = 0
        elif out == "held":
            self.safe = max(self.safe, Fv)
            if self.felt["load"] is None and felt.get("heft", 0) > 0:
                self.felt["load"] = float(felt["heft"])
            if Fv <= self.heft["force"]:
                self.felt["gentle"] = 1
        return out
