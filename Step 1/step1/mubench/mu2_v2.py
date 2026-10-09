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


class MU2v21(MU2v2):
    """v2.1 (OBS 5.52): fear of the irreversible also covers WHICH kind the object is, while the kinds' base rates rest
    on few objects. v2 weighed kinds by their counts, so a short life that met mostly full jars concluded "a jar is
    almost surely full", gripped glass at 14 N and never felt first (3 of 10 seeds broke 33-57% of their jars).
    v2.1 draws the base rates from their posterior (Dirichlet over the CRP counts), plans under each draw, and acts on a
    pessimistic percentile (1 - fear) of each action's value across draws: percentile optimisation (Delage & Mannor
    2010). A rare-but-real fragile kind weighs more than its frequency while the evidence for it is thin, and feeling
    first becomes worth it exactly then. The same draws are used for every value compared within one decision."""

    def __init__(self, *a, n_draws: int = 32, **kw):
        super().__init__(*a, **kw)
        self.S = n_draws
        self._theta = None

    def _draw_rates(self):
        conc = np.array([k.n for k in self.kinds] + [self.alpha], float)
        self._theta = self.rng.dirichlet(conc, size=self.S) if len(conc) > 1 else np.ones((self.S, 1))

    def _posterior_draws(self, felt, records, use_felt=True):
        """(S, kinds + 1): P(kind | looks, felt, outcomes) under each drawn set of base rates."""
        f = felt if use_felt else dict(load=None, gentle=None)
        L = []
        for k in self.kinds:
            pb, ph = self._means(k)
            kern = float(np.exp(-np.sum((self.app - k.app) ** 2) / (2 * self.sa ** 2)))
            L.append(kern * self._felt_lik(f, k) * self._outcome_lik(records, pb, ph))
        pbn, phn = self._new_kind_means(f)
        Ln = (C0 if f["load"] is not None else 1.0) * (0.5 if f["gentle"] is not None else 1.0)
        L.append(C0 * Ln * self._outcome_lik(records, pbn, phn))
        if self._theta is None or self._theta.shape[1] != len(L):
            self._draw_rates()
        w = self._theta * np.array(L)[None, :]
        s = w.sum(1, keepdims=True)
        return np.where(s > 0, w / np.maximum(s, 1e-300), 1.0 / w.shape[1])

    def _plan_draws(self, POST, PB, PH, lo, k_left):
        """The v2 plan, under every draw at once: Q is (forces, draws)."""
        S = POST.shape[0]
        j0 = int(np.searchsorted(FORCES, lo, side="right")) - 1
        memo = {}

        def surv(j):
            return np.ones(PB.shape[0]) if j <= j0 else (1 - PB[:, j]) * (1 - PH[:, j])

        def q(i, j, k):
            pj = POST * surv(j)[None, :]
            pj = pj / np.maximum(pj.sum(1, keepdims=True), 1e-300)
            b0 = PB[:, j] if j >= 0 else 0.0; h0 = PH[:, j] if j >= 0 else 0.0
            pbc = np.clip((PB[:, i] - b0) / np.maximum(1 - b0, 1e-9), 0, 1)
            phc = np.clip((PH[:, i] - h0) / np.maximum(1 - h0, 1e-9), 0, 1)
            cont = v(i, k - 1)
            val = pj @ ((1 - pbc) * phc) + (pj @ ((1 - pbc) * (1 - phc))) * cont
            return val - ATTEMPT_COST - EFFORT * FORCES[i]

        def v(j, k):
            if k <= 0 or j >= NF - 1:
                return np.zeros(S)
            if (j, k) not in memo:
                memo[(j, k)] = np.maximum(0.0, np.max(np.stack([q(i, j, k) for i in range(j + 1, NF)]), axis=0))
            return memo[(j, k)]

        Q = np.full((NF, S), -np.inf)
        for i in range(j0 + 1, NF):
            Q[i] = q(i, j0, k_left)
        return Q

    def _act_value(self, Q):
        """Per force: the pessimistic percentile of its value across base-rate draws (fear), or the mean."""
        ok = np.isfinite(Q[:, 0])
        if self.fear is None:
            return np.where(ok, np.where(np.isfinite(Q), Q, 0.0).mean(1), -np.inf)
        return np.where(ok, np.quantile(np.where(np.isfinite(Q), Q, -1e9), 1 - self.fear, axis=1), -np.inf)

    def _value_now(self, felt, records, lo, safe):
        saved = (self.felt, self.rec, self.lo, self.safe)
        self.felt, self.rec, self.lo, self.safe = felt, records, lo, safe
        try:
            POST = self._posterior_draws(felt, records, use_felt=self.felt_on)
            PB, PH = self._decision_probs(felt, sample=False)
            Qv = self._act_value(self._plan_draws(POST, PB, PH, lo, max(self.K - self.used, 1)))
            return float(max(0.0, np.max(Qv))) if np.isfinite(Qv).any() else 0.0
        finally:
            self.felt, self.rec, self.lo, self.safe = saved

    def choose(self):
        self._draw_rates()                                       # one set of base-rate draws per decision
        if self.can_probe and not self.probed and self.felt["gentle"] is None and self.kinds:
            if self._voi() > HEFT_COST:
                return "probe", None
        POST = self._posterior_draws(self.felt, self.rec, use_felt=self.felt_on)
        PB, PH = self._decision_probs(self.felt, sample=self.thompson)
        Qv = self._act_value(self._plan_draws(POST, PB, PH, self.lo, max(self.K - self.used, 1)))
        if not np.isfinite(Qv).any():
            return "grasp", float(FORCES[-1])
        return "grasp", float(FORCES[int(np.argmax(Qv))])


class MU2v22(MU2v2):
    """v2.2 (OBS 5.53): the value of feeling first is judged over the INDIVIDUAL past objects that look like this one —
    v0's question "which past object is this like?" — not over the merged kinds. Concepts merge what was never told
    apart: a life whose early jars were full grips later glass jars at 14 N without feeling them, each broken glass jar
    carries no felt weight, and it is folded into one "jar" kind ("jars sometimes break"). With one jar concept the heft
    shows nothing new, so it is never worth it (v2, seeds 23/24/28). Individual past objects keep the disagreement
    visible — this jar held at 3 N, that one needed 14 N, another broke at 7 N — so feeling first is worth it, the feel
    separates light jars from heavy ones, and a new kind forms by itself. Planning still uses the kinds (v2)."""

    def __init__(self, *a, same_obj: float = 6.0, max_ex: int = 40, **kw):
        super().__init__(*a, **kw)
        self.same, self.max_ex = same_obj, max_ex
        self.exemplars = []                                        # (appearance, records) of every past object
        self._ex_app = np.zeros((0, 8))

    def end_object(self, success, attempts, probes):
        super().end_object(success, attempts, probes)
        self.exemplars.append((self.app.copy(), list(self.rec)))
        self._ex_app = np.vstack([self._ex_app, self.app[None, :]])

    def _exemplar_probs(self, rec_o, PBf, PHf):
        """P(break), P(hold) at each force if this object WERE past object o: what o did is certain (the within-object
        physics) — held at F: holds above; slipped at F: slips at and below; survived F: safe at and below; broke at F:
        breaks at and above. What o never showed is filled from the kinds, as MU believes now (fear included)."""
        pb, ph = PBf.copy(), PHf.copy()
        held = [F for F, out, pr in rec_o if out == "held" and not pr]
        broke = [F for F, out, pr in rec_o if out == "broke"]
        slips = [F for F, out, pr in rec_o if out == "slip"]
        survived = [F for F, out, pr in rec_o if out != "broke"]
        if held:
            ph[FORCES >= min(held)] = 1.0
        if broke:
            pb[FORCES >= min(broke)] = 1.0
        pb[FORCES <= max([self.safe] + survived)] = 0.0
        ph[FORCES <= max([self.lo] + slips)] = 0.0
        return pb, ph

    def _voi(self):
        """Expected value of knowing WHICH past object this one is like, minus the value of the best plan without knowing
        it — both from the same look-alike past objects (the expected value of perfect information). Zero when they all
        agree on what to do (every egg needed a gentle grip); large when they disagree (this jar held at 3 N, that one
        needed 14 N, another broke at 7 N). Under total ignorance — nothing like it was ever met — feel first."""
        ex = []
        if self.exemplars:                                         # the `max_ex` most similar past objects (recall is finite)
            W = np.exp(-np.sum((self._ex_app - self.app[None, :]) ** 2, 1) / (2 * self.sa ** 2))
            for i in np.argsort(-W, kind="stable")[: self.max_ex * 2]:
                if W[i] > 0.05 and any(not p for _, _, p in self.exemplars[i][1]):
                    ex.append((float(W[i]), self.exemplars[i][1]))
                if len(ex) >= self.max_ex:
                    break
        if not ex:
            return np.inf
        post = self._posterior(self.felt, self.rec, use_felt=self.felt_on)
        PB, PH = self._decision_probs(self.felt, sample=False)
        PBf, PHf = post @ PB, post @ PH                              # what MU expects where o is silent
        rows = [self._exemplar_probs(rec_o, PBf, PHf) for _, rec_o in ex]
        PBx = np.array([r[0] for r in rows]); PHx = np.array([r[1] for r in rows])
        w = np.array([e[0] for e in ex]); w /= w.sum()
        k_left = max(self.K - self.used, 1)
        best = lambda Q: float(max(0.0, np.max(Q))) if np.isfinite(Q).any() else 0.0
        v_mix = best(self._plan(w, PBx, PHx, self.lo, k_left))                       # not knowing which one it is
        v_known = sum(wi * best(self._plan(np.eye(len(w))[i], PBx, PHx, self.lo, k_left)) for i, wi in enumerate(w))
        p_break = float(post @ PB[:, self._pi]) if FORCES[self._pi] > self.safe else 0.0
        return (1 - p_break) * v_known - v_mix

    def choose(self):
        if self.can_probe and not self.probed and self.felt["gentle"] is None:
            if self._voi() > HEFT_COST:
                return "probe", None
        return super().choose()


class MU2v23(MU2v22):
    """v2.3 (OBS 5.56): MU decides the GRIP, not only whether to feel first, from the individual past objects that look
    (and, once felt, feel) like this one — "which past object is this like?" — and uses its concepts only to fill in what
    a past object never showed.

    Why: concepts can be wrong. In one life (seed 37) glass jars were folded into the soap concept (both weigh ~0.15 kg),
    so for a fresh jar the concepts said "a full jar, 93%" and MU sometimes gripped glass at 14 N — while its own memory of
    individual jars said plainly that some held at 3 N and others needed 14 N, so a gentle first grip was right.

    What a past object never showed is filled in two ways — explore the reversible, fear the irreversible:
    - holding where o is silent: 50% ("maybe"), so trying a gentler grip is worth something;
    - breaking where o is silent: the upper credible bound of what ALL experience says about breaking at that force
      (a hierarchical prior over everything ever touched; each record counts `pop_w`): nothing it ever touched broke at
      3 N, many fragile things broke at 7 N and above, so gentle is safe and hard is risky.
    The posterior over past objects uses looks, feel (the still weight; whether the gentle heft lifted it) and everything
    this object has done so far. Objects that resemble nothing ever met are planned with the concepts (v2, with essence)."""

    def __init__(self, *a, pop_w: float = 0.1, **kw):
        super().__init__(*a, **kw)
        self.pop_w = pop_w
        self.pop_b = np.zeros(NF); self.pop_s = np.zeros(NF)      # all experience: broke at <= F / survived at >= F
        self.ex_felt = []

    def end_object(self, success, attempts, probes):
        MU2v2.end_object(self, success, attempts, probes)
        self.exemplars.append((self.app.copy(), list(self.rec)))
        self._ex_app = np.vstack([self._ex_app, self.app[None, :]])
        self.ex_felt.append(dict(self.felt))
        for F, out, pr in self.rec:
            if out == "broke":
                self.pop_b += FORCES >= F
            else:
                self.pop_s += FORCES <= F

    def _pop_break(self):
        pb = beta_upper(0.5 + self.pop_w * self.pop_b, 0.5 + self.pop_w * self.pop_s, self.fear if self.fear else 0.5, self.rng)
        return np.maximum.accumulate(pb)

    def _ex_rows(self, idx):
        """P(break), P(hold) per force for each past object in `idx`: certain where it showed, filled where it is silent."""
        popb = self._pop_break()
        PB, PH = [], []
        for i in idx:
            rec = self.exemplars[i][1]
            pb, ph = popb.copy(), np.full(NF, 0.5)
            held = [F for F, out, pr in rec if out == "held" and not pr]
            broke = [F for F, out, pr in rec if out == "broke"]
            slips = [F for F, out, pr in rec if out == "slip"]
            surv = [F for F, out, pr in rec if out != "broke"]
            if held:
                ph[FORCES >= min(held)] = 1.0
            if slips:
                ph[FORCES <= max(slips)] = 0.0
            if broke:
                pb[FORCES >= min(broke)] = 1.0
            if surv:
                pb[FORCES <= max(surv)] = 0.0
            PB.append(pb); PH.append(ph)
        PB, PH = np.array(PB), np.array(PH)
        PB[:, FORCES <= self.safe] = 0.0; PH[:, FORCES <= self.lo] = 0.0       # what THIS object already showed
        return PB, PH

    def _ex_felt_lik(self, fo):
        f, L = self.felt, 1.0
        if f["load"] is not None and fo["load"] is not None:
            L *= float(np.exp(-(f["load"] - fo["load"]) ** 2 / (2 * self.sl ** 2)))
        elif f["gentle"] is not None and fo["gentle"] is not None:
            L *= 1.0 if f["gentle"] == fo["gentle"] else 0.05
        return L

    def _look_alikes(self):
        if not self.exemplars:
            return []
        W = np.exp(-np.sum((self._ex_app - self.app[None, :]) ** 2, 1) / (2 * self.sa ** 2))
        out = []
        for i in np.argsort(-W, kind="stable")[: self.max_ex * 2]:
            if W[i] > 0.05 and any(not p for _, _, p in self.exemplars[i][1]):
                out.append((int(i), float(W[i])))
            if len(out) >= self.max_ex:
                break
        return out

    def _ex_posterior(self, la, PB, PH):
        """P(this object is like past object o | looks, feel, what this object has done so far)."""
        w = np.array([wi * self._ex_felt_lik(self.ex_felt[i]) for i, wi in la])
        for F, out, probe in self.rec:
            j = int(np.argmin(np.abs(FORCES - F)))
            if probe:
                continue                                       # the heft is scored by feel (gentle / still weight)
            if out == "broke":
                w = w * PB[:, j]
            elif out == "held":
                w = w * (1 - PB[:, j]) * PH[:, j]
            else:
                w = w * (1 - PB[:, j]) * (1 - PH[:, j])
        return w / w.sum() if w.sum() > 0 else None

    def _heft_lifts(self, i):
        """Would the gentle heft lift past object i? Known if it was felt; else judged from its still weight against the
        heaviest thing the heft ever lifted and the lightest thing that ever slipped out of it; else unknown (0.5)."""
        f = self.ex_felt[i]
        if f["gentle"] is not None:
            return float(f["gentle"])
        if f["load"] is not None:
            up = [g["load"] for g in self.ex_felt if g["gentle"] == 1 and g["load"] is not None]
            down = [g["load"] for g in self.ex_felt if g["gentle"] == 0 and g["load"] is not None]
            if up and down:
                return 1.0 if f["load"] <= 0.5 * (max(up) + min(down)) else 0.0
        return 0.5

    def _voi(self):
        """The value of what the gentle heft would actually show (expected value of sample information): for each
        look-alike past object, would the heft lift it or not; how would the plan change after each outcome. Zero when
        the heft cannot tell the candidates apart (every brick slips out of it), large when it can (a glass jar lifts, a
        full one slips). A heft can itself break what is fragile."""
        la = self._look_alikes()
        if not la:
            return np.inf
        saved = (self.lo, self.safe)
        k_left = max(self.K - self.used, 1)
        best = lambda Q: float(max(0.0, np.max(Q))) if np.isfinite(Q).any() else 0.0
        try:
            idx = [i for i, _ in la]
            PB, PH = self._ex_rows(idx)
            w = self._ex_posterior(la, PB, PH)
            if w is None:
                return 0.0
            v_now = best(self._plan(w, PB, PH, self.lo, k_left))
            p_break = float(w @ PB[:, self._pi]) if FORCES[self._pi] > self.safe else 0.0
            a = np.array([self._heft_lifts(i) for i in idx])
            hf = self.heft["force"]
            exp_v = 0.0
            for lifted, p_o in ((True, a), (False, 1 - a)):
                po = float(w @ p_o)
                if po < 1e-6:
                    continue
                self.safe = max(saved[1], hf); self.lo = saved[0] if lifted else max(saved[0], hf)
                PB2, PH2 = self._ex_rows(idx)
                exp_v += po * best(self._plan(w * p_o / po, PB2, PH2, self.lo, k_left))
            return (1 - p_break) * exp_v - v_now
        finally:
            self.lo, self.safe = saved

    def choose(self):
        if self.can_probe and not self.probed and self.felt["gentle"] is None:
            if self._voi() > HEFT_COST:
                return "probe", None
        la = self._look_alikes()
        if la:
            PB, PH = self._ex_rows([i for i, _ in la])
            w = self._ex_posterior(la, PB, PH)
            if w is not None:
                Q = self._plan(w, PB, PH, self.lo, max(self.K - self.used, 1))
                if np.isfinite(Q).any():
                    return "grasp", float(FORCES[int(np.argmax(Q))])
        return MU2v2.choose(self)                                # nothing like it ever met: plan with the concepts


class MU2v24(MU2v23):
    """v2.4 (OBS 5.57): a safety floor learned from experience. v2.3 filled what a past object never showed about breaking
    from all experience (each record x0.1) at every force. That evidence is selection-biased: MU mostly grips ROBUST
    things hard, so after ~1,000 objects "hard grips rarely break anything" became near-certain and filled the unknown
    fragility of glass jars — 158 of v2.3's 165 online breaks (all glass) came after object 1,000. A fixed-strength
    hyperprior does not help: the population MEAN itself is biased (unit test, OBS 5.57).
    v2.4 trusts all experience only BELOW the gentlest force at which anything has ever broken. At and above that floor,
    what a past object never showed is feared (the prior's upper credible bound), unless that object showed otherwise.
    A young MU that has broken an egg at 7 N treats 3-5 N as safe to explore and 7 N and above as unknown; robust objects
    piling up can never move the floor. Before anything has broken, all experience is used (v2.3)."""

    def _pop_break(self):
        pb = super()._pop_break()
        if self.pop_b.any():
            floor = FORCES[int(np.argmax(self.pop_b > 0))]          # the gentlest force at which something broke
            pb = np.where(FORCES >= floor, float(beta_upper(0.5, 0.5, self.fear if self.fear else 0.5)), pb)
        return np.maximum.accumulate(pb)


class MU2v25(MU2v24):
    """v2.5 (OBS 5.59): a LAW of the world, learned across kinds — fragility goes with feel. Things too heavy for the
    gentle heft (bricks, full jars, full cans, dumbbells...) have, in MU's experience, never broken; light things often
    have (eggs, glass jars, empty cans). v2.4 kept one break prior for all experience, so a never-seen heavy object (a
    2.5 kg kettlebell needing 30 N) was feared like a fragile one: MU crept 5 -> 7 -> 10 -> 14 N and ran out of attempts.
    v2.5 keeps experience about breaking separately for each FEEL class — lifted by the gentle heft or not — with v2.4's
    safety floor inside each class (the gentlest force at which something OF THAT CLASS broke). An object whose feel class
    is known gets its class's expectations, for what its look-alikes never showed and for a never-seen kind; an unfelt
    object gets all experience (v2.4)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.cls_b = np.zeros((2, NF)); self.cls_s = np.zeros((2, NF)); self.cls_n = np.zeros(2)

    def end_object(self, success, attempts, probes):
        super().end_object(success, attempts, probes)
        g = self.felt["gentle"]
        if g is not None:
            self.cls_n[g] += 1
            for F, out, pr in self.rec:
                if out == "broke":
                    self.cls_b[g] += FORCES >= F
                else:
                    self.cls_s[g] += FORCES <= F

    def _class_break(self, g):
        q = self.fear if self.fear else 0.5
        pb = beta_upper(0.5 + self.pop_w * self.cls_b[g], 0.5 + self.pop_w * self.cls_s[g], q, self.rng)
        if self.cls_b[g].any():                                     # the safety floor, within the class
            floor = FORCES[int(np.argmax(self.cls_b[g] > 0))]
            pb = np.where(FORCES >= floor, float(beta_upper(0.5, 0.5, q)), pb)
        return np.maximum.accumulate(pb)

    def _pop_break(self):
        g = self.felt["gentle"] if hasattr(self, "felt") else None
        if g is not None and self.cls_n[g] >= 5:
            return self._class_break(g)
        return super()._pop_break()

    def _decision_probs(self, felt, sample):
        PB, PH = super()._decision_probs(felt, sample)
        g = felt["gentle"] if self.felt_on else None
        if g is not None and self.cls_n[g] >= 5:                    # a never-seen kind of a known feel class
            pbn = (1 - self.essence) * self._class_break(g) + self.essence * PB[-1]
            pbn[FORCES <= self.safe] = 0.0
            PB[-1] = np.maximum.accumulate(np.minimum(PB[-1], pbn))
        return PB, PH


class MU2E(MU2v24):
    """MU-2 WITH EMOTION (IDEA.md §MU: emotion = "what matters now, how far to trust memory, and when I am stuck";
    OBS 5.60). Built on v2.4, adding the functional emotion of MU-1 (math/14, math/16) to manipulation. Nothing here is a
    reward or a loss; every signal is derived from what MU's own body met.

    E1  memory trusts itself less after a surprise. When an object finishes, MU asks how likely its concept has CHANGED,
        given what the object did (a Bayesian change-point posterior, Nassar et al. 2010, as in MU-1):
            Omega = h L0 / (h L0 + (1 - h) L_k),
        with L_k the likelihood of the object's outcomes under the concept's beliefs, L0 under "anything" (broad), and h
        the hazard of change. The concept's evidence and its past cases are faded by (1 - Omega), so a changed thing is
        re-learned from new experience instead of being outvoted by stale memory.
    E2  emotion -> memory (shared changes). A mood of recent surprise, m <- (1 - r) m + r Omega, raises the hazard of
        change for EVERY belief: h = q0 + g m, and every concept and past case fades by (1 - h) per object. After one
        family betrays it, MU believes the next betrayal sooner (anxiety generalises, P4b in MU-1). Lesion: link=False.
    E3  mood -> caution. Recent irreversible losses (breaks) raise anxiety a <- (1 - r) a + r [broke]; fear of the
        irreversible is fear_base + (0.97 - fear_base) tanh(3 a): it EMERGES from what happened, around an innate base.
    E4  stuck -> the MU jump. After two slips on one object MU is stuck; it either continues its plan or changes level
        (doubles the force), choosing between them from FELT MEMORY of what each did when stuck before (Beta beliefs,
        posterior sampling), as MU-1 chose its jump.
    """

    def __init__(self, *a, link: bool = True, mood_fear: bool = True, jump: bool = True, q0: float = 0.002,
                 hazard_gain: float = 0.3, mood_rate: float = 0.3, fear_base: float = 0.75, e1v2: bool = False,
                 hcp: float = 0.5, feel_law: bool = False, blame_looks: bool = False, **kw):
        super().__init__(*a, **kw)
        self.link, self.mood_fear, self.jump_on = link, mood_fear, jump
        # E1 v2 (OBS 5.65): EXPECTED vs UNEXPECTED uncertainty (Yu & Dayan 2005), held per memory. v1 judged surprise
        # against single past cases taken as certain, so ordinary variation within a kind (one full jar held at 10 N, the
        # next slips at 10 N) looked impossible (Omega = 1 on 77 of 300 childhood objects) and wiped every memory of that
        # kind — the glass jars a protected child had held gently among them. In v2 EACH past case learns how reliable it
        # is: how often it predicted the objects it resembled (a full-jar case among glass jars is right ~half the time;
        # a dry-brick case almost always). A case is retired only when its current RUN of failures is too long for that
        # reliability: P(it went stale) = h / (h + (1 - h)(1 - p)^run). Two failures of a 95%-reliable case retire it
        # (the bricks turned wet); three failures of a 50% case in a look-alike mix do not (expected uncertainty).
        # A success resets the run. Object-level surprise (for mood) uses the cases' joint predictive with room for "new".
        self.e1v2 = e1v2
        self.ex_hits, self.ex_miss, self.ex_run, self.ex_e2, self.ex_rt = [], [], [], [], []
        self.ex_shock = []                  # v2: a surprising object's immediate, targeted shock to the cases it contradicted
        self.vigil = []                     # OBS 5.71: [appearance, strength] of recent surprises (vigilance, with touch)
        # E2 v3 — ANXIETY -> CHECKING (OBS 5.77; set by MU2EB(anxiety=True)). v1's mood (a running mean of the change-point
        # posterior) was damped in OBS 5.66 to stop it driving forgetting, and has been inert since (mood <= 0.005; the
        # link clipped at hcp = 0.5): lesioning it changes nothing. Here anxiety does what anxious people do — CHECK —
        # and never forgets anything. A genuine surprise (trusted memory mostly wrong) sets anxiety to 1; it fades x0.8
        # per object. While anxious MU feels ANY object first (not only look-alikes of the surprise, as vigilance does)
        # when anxiety x P(changes come together) x what a surprise costs > the cost of feeling. P(changes come together)
        # is learned: after each genuine surprise, does another kind betray MU within 30 objects (shared) or not (solo)?
        self.anxiety_on = False; self.anx2 = 0.0; self.share_ab = [1.0, 1.0]; self.surp_open = []
        self.loss_hat = 0.15; self.t_obj = 0; self._surprised_now = False
        # E5 — WORLDS COME BACK (OBS 5.83; IDEA.md: emotion "how far to trust memory" as a slow, global state learned from
        # life). E1 retires memories a surprise has shown stale. In a world that keeps flipping between two states (a table
        # wet, then dry, then wet again) that throws away exactly what will be needed next time: after the wet table came
        # back, the emotional mind pushed 5-6% of pucks off the edge vs 1% for the same mind without emotion, which never
        # forgot (OBS 5.82). Here MU learns HOW VOLATILE ITS WORLD IS: every genuine surprise is either an old world coming
        # back (memories retired earlier turn out right) or something new. Once a world has come back, retired memories
        # keep a trust floor of 0.5 x P(a world comes back): held in reserve, not forgotten. Set by MU2EB(reserve=True).
        self.reserve_on = False; self.returns_ab = [1.0, 1.0]; self.returns_seen = 0
        # the FEEL LAW (OBS 5.67; v2.5's law, applied per past case): what a past object never showed about breaking is
        # filled from the experience of ITS felt class — things too heavy for the gentle heft have, in MU's experience,
        # never broken — instead of from all experience. A past brick held at 10 N then answers "would 20 N crush it?" with
        # "heavy things don't break", not with fear's generic guess; light past objects keep the cautious fill.
        self.feel_law = feel_law
        self.blame_looks = blame_looks      # v2 (OBS 5.67): who is to blame is judged by the looks (what MU knew before acting)
        self.cls_b = np.zeros((2, NF)); self.cls_s = np.zeros((2, NF)); self.cls_n = np.zeros(2)
        # v2 separates two jobs v1 gave one hazard: hcp is the prior that a KIND changed at this object (judged per object,
        # raised by mood), while every memory keeps fading only slowly (q0 + gain x mood, E2)
        self.hcp = hcp
        self.q0, self.hg, self.mr, self.fear_base = q0, hazard_gain, mood_rate, fear_base
        self.mood, self.anx = 0.0, 0.0
        self.ex_trust, self.ex_kind = [], []
        self.jump_ab = {"continue": np.array([1.0, 1.0]), "double": np.array([1.0, 1.0])}   # success / failure when stuck
        self.jumped = None; self.omega_hist = []
        if self.mood_fear and self.fear is not None:
            self.fear = self.fear_base

    # ---------------------------------------------------------------- E1 + E2: surprise, doubt and mood, once per object
    def end_object(self, success, attempts, probes):
        post = self._posterior(self.felt, self.rec, include_new=False, use_felt=self.felt_on) if self.kinds else None
        omega = 0.0
        h = self.q0 + (self.hg * self.mood if self.link else 0.0)
        la = self._look_alikes() if self.exemplars else []
        grasps = [r for r in self.rec if not r[2]]
        if la and grasps and (h > 0 or (self.e1v2 and self.hcp > 0)):
            # E1: surprise = how badly the remembered CASES explain what this object did (each case is certain about
            # what it showed). "None of my bricks ever slipped at 14 N" is strong evidence; a concept's average is not.
            saved = (self.lo, self.safe); self.lo, self.safe = 0.0, 0.0
            try:
                idx = [i for i, _ in la]; PB, PH = self._ex_rows(idx)
            finally:
                self.lo, self.safe = saved
            w = np.array([wi * self._ex_felt_lik(self.ex_felt[i]) for i, wi in la]); w = w / w.sum() if w.sum() > 0 else w
            Lc = np.ones(len(idx))
            for F, out, probe in grasps:
                j = int(np.argmin(np.abs(FORCES - F)))
                Lc = Lc * (PB[:, j] if out == "broke" else ((1 - PB[:, j]) * PH[:, j] if out == "held" else (1 - PB[:, j]) * (1 - PH[:, j])))
            L_cases = float(w @ Lc)
            L0 = 0.25 ** len(grasps)                                        # "anything": each outcome a coin flip
            if self.e1v2:
                raw = np.array([wi for _, wi in la]); n_eff = float(raw.sum() ** 2 / max((raw ** 2).sum(), 1e-12))
                L_pred = (n_eff * L_cases + L0) / (n_eff + 1.0)            # the cases together, with room for "new"
                hc = min(0.5, self.hcp + (self.hg * self.mood if self.link else 0.0))
                hm = min(0.5, max(h, 1e-6))                                  # the mood's surprise: v1's small hazard (OBS 5.66)
                omega = float(hm * L0 / (hm * L0 + (1 - hm) * L_pred))
                shock = float(hc * L0 / (hc * L0 + (1 - hc) * L_pred))      # how surprising this object was, with the
                self._e1v2_cases(grasps, hc, shock)                          # prior that a KIND changed
            else:
                omega = float(h * L0 / (h * L0 + (1 - h) * L_cases))
            if omega > 1e-3 and not self.e1v2:                              # fade the cases that failed to explain it
                for i, _ in la:
                    self.ex_trust[i] *= (1 - omega)
                if post is not None and len(post) and post.sum() > 0:       # and the concept they belong to
                    kind = self.kinds[int(np.argmax(post))]
                    for arr in ("ab", "bb", "ah", "bh"):
                        v = getattr(kind, arr); setattr(kind, arr, 0.5 + (1 - omega) * (v - 0.5))
        self.omega_hist.append(omega)
        for kind in self.kinds:                                             # E2: every belief fades with the hazard
            for arr in ("ab", "bb", "ah", "bh"):
                v = getattr(kind, arr); setattr(kind, arr, 0.5 + (1 - h) * (v - 0.5))
        if self.e1v2:
            self.ex_e2 = [t * (1 - h) for t in self.ex_e2]
            self.ex_trust = [e * r * k for e, r, k in zip(self.ex_e2, self.ex_rt, self.ex_shock)]
            if self.reserve_on and self.returns_seen >= 1:                 # E5: retired memories held in reserve
                floor = 0.5 * self.returns_ab[0] / sum(self.returns_ab)
                self.ex_trust = [max(t, floor * e) for t, e in zip(self.ex_trust, self.ex_e2)]
        else:
            self.ex_trust = [t * (1 - h) for t in self.ex_trust]
        self.mood = (1 - self.mr) * self.mood + self.mr * omega
        broke = any(out == "broke" for _, out, _ in self.rec)
        self.anx = (1 - self.mr) * self.anx + self.mr * float(broke)
        if self.mood_fear and self.fear is not None:                        # E3: caution from recent losses
            self.fear = float(self.fear_base + (0.97 - self.fear_base) * np.tanh(3 * self.anx))
        if self.anxiety_on:                                                 # E2 v3: anxiety fades; episodes settle
            self._anxiety_tick(success, attempts, probes)
        if self.jumped is not None:                                         # E4: remember what the jump did
            self.jump_ab[self.jumped] += (1.0, 0.0) if success else (0.0, 1.0)
        if self.feel_law and self.felt["gentle"] is not None:              # the feel law's experience, per felt class
            g = int(self.felt["gentle"]); self.cls_n[g] += 1
            for F, out, pr in self.rec:
                if out == "broke":
                    self.cls_b[g] += FORCES >= F
                else:
                    self.cls_s[g] += FORCES <= F
        n_before = len(self.exemplars)
        super().end_object(success, attempts, probes)
        if len(self.exemplars) > n_before:
            post2 = self._posterior(self.felt, self.rec, include_new=False, use_felt=self.felt_on) if self.kinds else None
            self.ex_trust.append(1.0)
            self.ex_kind.append(int(np.argmax(post2)) if post2 is not None and len(post2) else -1)
            if self.e1v2:                                                   # a fresh memory: untested, trusted
                self.ex_hits.append(1.0); self.ex_miss.append(0.5); self.ex_run.append(0.0); self.ex_e2.append(1.0); self.ex_rt.append(1.0)
                self.ex_shock.append(1.0)

    def _remap_choice(self):
        """The jump that re-maps (MU2EB overrides); None = no re-mapping possible here."""
        return None

    def _genuine_surprise(self):
        """E2 v3: a genuine surprise sets anxiety to 1 and settles whether changes come together: an open episode of an
        earlier surprise on a DIFFERENT kind (not a look-alike) within 30 objects counts as shared."""
        self._surprised_now = True; self.anx2 = 1.0
        still = []
        for t0, a0 in self.surp_open:
            if float(np.exp(-np.sum((self.app - a0) ** 2) / (2 * self.sa ** 2))) < 0.3:   # another kind betrayed too
                self.share_ab[0] += 1.0
            else:
                still.append((t0, a0))
        self.surp_open = still + [(self.t_obj, self.app.copy())]

    def _anxiety_tick(self, success, attempts, probes):
        """Once per object: anxiety fades; episodes 30 objects old with no other kind betraying count as solo; what a
        surprise costs is learned from the surprising objects themselves (0.95 - their score)."""
        if self._surprised_now:
            sc = success - 0.05 * attempts - 0.03 * probes
            self.loss_hat = 0.8 * self.loss_hat + 0.2 * max(0.0, 0.95 - sc)
        self._surprised_now = False
        self.anx2 *= 0.8; self.t_obj += 1
        keep = []
        for t0, a0 in self.surp_open:
            if self.t_obj - t0 > 30:
                self.share_ab[1] += 1.0
            else:
                keep.append((t0, a0))
        self.surp_open = keep

    def _anxious_check(self):
        """Feel this object first because MU is anxious? Expected loss avoided vs the cost of feeling."""
        p_share = self.share_ab[0] / sum(self.share_ab)
        return self.anx2 * p_share * self.loss_hat > HEFT_COST

    @staticmethod
    def _case_verdict(rec, grasps):
        """Was past case `rec` RIGHT about this object? Judged only on what the case actually knows (its certain physics:
        held at F -> holds above F; slipped at F -> slips below F; broke at F -> breaks above F; survived F -> safe below
        F). Where the case is silent it is neither right nor wrong (OBS 5.66: judging cases on fear-filled unknowns made
        every gently-held glass case "wrong" whenever a later glass jar was gripped a little firmer, and over a long life
        the fragile look-alikes were retired). Returns 1.0 (right), 0.0 (wrong) or None (nothing decisive)."""
        held = [F for F, o, pr in rec if o == "held" and not pr]
        slips = [F for F, o, pr in rec if o == "slip"]
        broke = [F for F, o, pr in rec if o == "broke"]
        surv = [F for F, o, pr in rec if o != "broke"]
        decisive = False
        for F, out, _ in grasps:
            pb = 1 if (broke and F >= min(broke)) else (0 if (surv and F <= max(surv)) else None)
            ph = 1 if (held and F >= min(held)) else (0 if (slips and F <= max(slips)) else None)
            if out == "broke":
                if pb == 0:
                    return 0.0
                decisive |= pb == 1
            elif out == "held":
                if pb == 1 or ph == 0:
                    return 0.0
                decisive |= ph == 1 or pb == 0
            else:                                                            # slipped
                if pb == 1 or ph == 1:
                    return 0.0
                decisive |= ph == 0
        return 1.0 if decisive else None

    def _e1v2_cases(self, grasps, hc, shock=0.0):
        """E1 v2: every past case that this object resembled (by looks and feel, NOT by trust, so a retired case can be
        confirmed again if the world changes back) updates its reliability and its run of failures."""
        raw = MU2v23._look_alikes(self)
        if not raw:
            return
        # responsibility by what MU could tell BEFORE acting — the looks (OBS 5.67). After success the object's felt load
        # is known (a cold button feels stiffer), and judged by it the old cases looked "unlike this object", were never
        # blamed and never retired — while before the next press MU still could not feel the difference
        pi = np.array([wi if self.blame_looks else wi * self._ex_felt_lik(self.ex_felt[i]) for i, wi in raw])
        if pi.max() <= 0:
            return
        r = pi / pi.max()                                                   # how much this object was "like" each case
        verdicts = [(i, r_i, self._case_verdict(self.exemplars[i][1], grasps)) for (i, _), r_i in zip(raw, r)
                    if r_i >= 0.05 and i < len(self.ex_hits)]
        # how much of TRUSTED memory got this object wrong: 1 = nobody saw it coming (a real surprise: the bricks turned
        # wet); 0 = everything that knew something was right. In a look-alike mix the other sub-kind explains the object,
        # so a case's failure there is EXPECTED and counts little (OBS 5.66).
        dec = [(i, r_i, v) for i, r_i, v in verdicts if v is not None]
        if not dec:
            return
        tw = lambda i, r_i: (self.ex_trust[i] if i < len(self.ex_trust) else 1.0) * r_i
        Ww = sum(tw(i, r_i) for i, r_i, v in dec if v == 0.0); Wr = sum(tw(i, r_i) for i, r_i, v in dec if v == 1.0)
        wrong_share = Ww / (Ww + Wr) if Ww + Wr > 0 else 0.0
        # the shock, as a change-point posterior should apply it: after an object this surprising (P(change) = shock), the
        # cases it contradicted keep, AS A GROUP, (1 - shock)/shock of the weight of the new experience (one case, trust 1).
        # Thirty old dry-brick cases do not outvote the one wet brick that just surprised; in a look-alike mix the
        # surprise is small and the group already weighs less than that, so nothing is shocked.
        target = (1.0 - shock) / max(shock, 1e-6)
        factor = min(1.0, target / Ww) if Ww > 0 else 1.0
        if wrong_share > 0.5 and shock > 0.5:                              # a genuine surprise: be vigilant with look-alikes
            self.vigil = [v for v in self.vigil if v[1] > 0.1] + [[self.app.copy(), 1.0]]
            if self.anxiety_on:
                self._genuine_surprise()
            if self.reserve_on:                                             # E5: did an old world come back?
                came_back = any(v == 1.0 and i < len(self.ex_trust) and self.ex_trust[i] < 0.3 for i, r_i, v in dec)
                self.returns_ab[0 if came_back else 1] += 1.0; self.returns_seen += came_back
        for i, r_i, hit in dec:
            if hit > 0.5:                                                    # right, in proportion to how many were wrong:
                keep = 1.0 - wrong_share                                     # agreeing with everyone restores nothing (a wet
                if self.ex_run[i] > 0:                                       # brick gripped at 20 N holds, as dry ones would)
                    self.ex_miss[i] += self.ex_run[i] * wrong_share          # (that part of the run was ordinary variation)
                self.ex_run[i] *= keep
                self.ex_shock[i] += (1.0 - self.ex_shock[i]) * wrong_share
                self.ex_hits[i] += r_i
            else:                                                            # wrong: a surprise for the run in proportion to
                self.ex_run[i] += r_i * wrong_share                          # how much of memory was wrong too (CUSUM, judged
                self.ex_shock[i] *= factor ** r_i                            # on the record before the run)
            p = self.ex_hits[i] / (self.ex_hits[i] + self.ex_miss[i])
            stale = hc / (hc + (1 - hc) * (1 - p) ** self.ex_run[i])
            self.ex_rt[i] = float(min(1.0, max(0.0, (1.0 - stale) / (1.0 - hc))))

    def start_object(self, app):
        super().start_object(app)
        self.jumped = None

    def _ex_rows(self, idx):
        PB, PH = super()._ex_rows(idx)
        if not self.feel_law:
            return PB, PH
        q = self.fear if self.fear else 0.5
        fills = {}
        for r, i in enumerate(idx):
            g = self.ex_felt[i]["gentle"] if i < len(self.ex_felt) else None
            if g is None or self.cls_n[int(g)] < 5:
                continue
            g = int(g)
            if g not in fills:                                              # the class's break prior, with v2.4's floor
                cb = beta_upper(0.5 + self.pop_w * self.cls_b[g], 0.5 + self.pop_w * self.cls_s[g], q, self.rng)
                if self.cls_b[g].any():
                    floor = FORCES[int(np.argmax(self.cls_b[g] > 0))]
                    cb = np.where(FORCES >= floor, float(beta_upper(0.5, 0.5, q)), cb)
                fills[g] = np.maximum.accumulate(cb)
            rec = self.exemplars[i][1]
            broke = [F for F, o, pr in rec if o == "broke"]; surv = [F for F, o, pr in rec if o != "broke"]
            unknown = np.ones(NF, bool)
            if broke:
                unknown &= ~(FORCES >= min(broke))
            if surv:
                unknown &= ~(FORCES <= max(surv))
            PB[r, unknown] = fills[g][unknown]
        PB[:, FORCES <= self.safe] = 0.0
        return PB, PH

    # past cases count by how much they are still trusted
    def _look_alikes(self):
        if self.e1v2 and self.exemplars:
            # v2 (OBS 5.66): choose the look-alikes by LOOKS x TRUST. v1 took the 40 best-looking cases and then dropped the
            # untrusted ones; after thousands of objects most similar-looking cases are old and faded, so the trusted set
            # shrank to one or two recent cases — and when those were full jars, glass was gripped hard (late-life drift).
            W = np.exp(-np.sum((self._ex_app - self.app[None, :]) ** 2, 1) / (2 * self.sa ** 2))
            told = getattr(self, "words_now", None)
            if told and getattr(self, "ex_words", None):                    # words heard call up the cases named alike
                Wd = np.array([len(told & self.ex_words[i]) / len(told) if i < len(self.ex_words) else 0.0
                               for i in range(len(W))])
                W = np.maximum(W, Wd)
            T = np.ones(len(W)); n = min(len(W), len(self.ex_trust)); T[:n] = np.asarray(self.ex_trust[:n])
            S = W * T
            out = []
            for i in np.argsort(-S, kind="stable")[: self.max_ex * 3]:
                if W[i] > 0.05 and T[i] > 1e-3 and any(not p for _, _, p in self.exemplars[i][1]):
                    out.append((int(i), float(S[i])))
                if len(out) >= self.max_ex:
                    break
            return out
        la = super()._look_alikes()
        return [(i, w * (self.ex_trust[i] if i < len(self.ex_trust) else 1.0)) for i, w in la
                if (self.ex_trust[i] if i < len(self.ex_trust) else 1.0) > 1e-3]

    # ---------------------------------------------------------------- E4: stuck -> the jump
    def choose(self):
        slips = sum(1 for _, out, pr in self.rec if out == "slip" and not pr)
        if self.jump_on and slips >= 2 and self.lo > 0:
            if self.jumped is None:                                         # decide once per object, from felt memory
                draws = {k: self.rng.beta(*v) for k, v in self.jump_ab.items()}
                self.jumped = max(draws, key=draws.get)
            if self.jumped == "remap":                                      # the MU jump v2 (OBS 5.80): slip a concept
                F = self._remap_choice()
                if F is not None:
                    return "grasp", F
            if self.jumped == "double":
                F = FORCES[min(int(np.searchsorted(FORCES, 2 * self.lo)), NF - 1)]
                ok = FORCES > self.lo
                F = float(F if F > self.lo else FORCES[ok][0] if ok.any() else FORCES[-1])
                if getattr(self, "forced", False):                          # never a grip believed unable to hold
                    ph = self._hold_now()
                    if ph is not None:
                        live = (FORCES >= F) & (ph >= 0.02)
                        if live.any():
                            F = float(FORCES[live][0])
                return "grasp", F
        return super().choose()


class MU2EB(MU2E):
    """MU-2 with emotion AND the body's pain (IDEA.md: "value is what an outcome does to the body's needs"; OBS 5.61), and
    a self-prediction for KNOWING ITSELF.

    Pain. Every attempt and every heft costs what MU expects it to do to its body: w_pain x the burn that this kind of
    thing gave per touch before (learned from felt pain, per past case and per concept). A hot pan therefore makes a
    fumbled grip or an extra feel expensive, and MU learns to take hot things decisively — as a burned hand does.
    Nothing tells MU which things are hot; it learns it by touching them.

    Self-prediction. Before every grip MU states its BELIEF that the grip will hold (the mixture over its past cases or
    concepts, with plain means — fear shapes what MU does, not what it believes); the runner stores it with the outcome,
    so the calibration of MU's knowledge of itself can be measured (IDEA.md, ADR-E49: knowing itself)."""

    def __init__(self, *a, w_pain: float = 0.05, touch: bool = False, law: bool = False, law_fill: bool = False,
                 forced: bool = False, anxiety: bool = False, reserve: bool = False, remap: bool = False, feel_load: bool = False,
                 feel_sigma: float | None = None, feel_bounds: bool = False, body_schema: bool = False,
                 jump_remap: bool = False, **kw):
        super().__init__(*a, **kw)
        # DOUBT THE LOOKS (OBS 5.78; IDEA.md: "alike means acts alike on my body"; concepts may slip, as in Copycat). When
        # what MU feels (the gentle probe's touch) is unlike what this object's look-alikes ever felt, but like what other
        # things felt, MU doubts the looks and recalls the cases that FELT alike, across all kinds: a cold doorbell that
        # feels as stiff as an industrial button is handled like one. The doubt is a small Bayesian comparison of "it is
        # what it looks like" (the look-alikes' felt readings) and "it is like something that felt this way" (all trusted
        # experience), with prior 0.9 for the looks. feel_load: a past case's felt reading is its touch, else the reading
        # taken while acting on it (in press both are the button's stiffness); without it only probed cases can disagree.
        self.remap, self.feel_load = remap, feel_load; self.last_doubt = 0.0
        # FELT ALIKE (OBS 5.78): two felt readings count as alike within HALF A LEVEL STEP (levels are spaced about x1.4
        # apart, so feel_sigma = 0.17 in log units): things that differ by more will need different levels. OBS 5.71's
        # width (a quarter of the reading) could not tell a x1.4 colder button from an ordinary one. None = that width.
        self.feel_sigma = feel_sigma
        # BOUNDS (OBS 5.78): when a lid or drawer held fast, its felt reading is only "at least this tight" (heft_bound).
        # With feel_bounds a bound disagrees only with a reading clearly BELOW it, two bounds say nothing about each
        # other, and the law learns only from exact readings.
        self.feel_bounds = feel_bounds; self._feelv_arr = np.zeros(0); self._feelb_arr = np.zeros(0, bool)
        # MU LEARNS ITS OWN ARM (OBS 5.80; IDEA.md "knowing itself": MU learns its own body, not innate). In the grasp
        # task the pull felt on the arm during the gentle heft is its own lift transient + what the fingers carry. When the
        # heft lifts the object, MU also feels its weight, so pull - weight = its own arm: it learns that (a running mean).
        # When the heft cannot lift it, the fingers carry only what their friction holds, so the object is AT LEAST
        # (pull - own arm) heavy: a bound, not a weight. Without this, the raw pull of a slipping kettlebell (1.6) was
        # taken as a weight like a held brick's (1.45-1.6), so it "felt like a brick".
        self.body_schema = body_schema; self.own_n = 0; self.own_pull = 0.0
        # THE MU JUMP v2 (OBS 5.80; IDEA.md: when stuck, MU "re-maps, slips a concept"). E4's "double the force" overshot
        # (a cold doorbell slipped at 10 N, the jump went to 20 N, so MU never learned that 14 N works) and cost a little
        # in the changing world (OBS 5.79). With jump_remap a third way out of being stuck joins "continue the plan" and
        # "double": "re-map": drop the looks and recall the past things, of ANY kind, that behaved as this object just did (no
        # contradiction with its slips, holds and breaks), weighted by trust and by how alike they felt; plan from them.
        # Which way to take is still chosen from felt memory of what each did when stuck before. The re-map is a THIRD way
        # out, beside continuing and doubling: replacing the doubling cost 0.010 of a press life, where doubling escapes
        # the real e-stop (feared like its fragile look-alike) 12 times in 14.
        self.jump_remap = jump_remap; self.remapped = 0
        if jump_remap:
            self.jump_ab = {"continue": np.array([1.0, 1.0]), "double": np.array([1.0, 1.0]), "remap": np.array([1.0, 1.0])}
        self.anxiety_on = anxiety                                   # E2 v3: anxiety -> checking (OBS 5.77; needs touch)
        self.reserve_on = reserve                                   # E5: worlds come back (OBS 5.83)
        self.w_pain = w_pain
        self.ex_pain = []; self.rec_pain = []
        # TOUCH (OBS 5.71): the gentle probe's felt RESISTANCE (how stiff the button, how tight the lid, how stuck the
        # drawer, how heavily the arm was pulled) is remembered with every case and makes cases that felt alike count as
        # alike; and feeling first is valued by what the touch would tell (cases that look alike but felt different and
        # needed different things), not only by whether the gentlest level already worked. Vigilance after a change
        # follows by itself: the look-alikes then split into an old and a new kind that feel different.
        self.touch_on = touch
        # WORDS GROUNDED IN FEELING (OBS 5.72; IDEA.md MU-3: "MU can be told 'hot!' and believe it before touching"). A
        # word the child hears is stored with the object's case; what the word MEANS to the child is the set of its own
        # cases that were named with it — what those objects did to its body (Harnad 1990). Hearing it again calls those
        # cases up as look-alikes (each shared word counts like a perfect look-alike), so a glass brick told "fragile" is
        # handled like the eggs and glass jars the child learned the word with, not like the bricks it looks like.
        self.ex_words = []; self.words_now = set()
        # METACOGNITION (OBS 5.73; IDEA.md "knowing itself"): MU keeps a record of its own raw beliefs and what then
        # happened (10 bins of belief; with the touch mind) and reports its confidence corrected by that record: a
        # learned correction of its own over-confidence. It changes no decision, only how well MU knows itself.
        self.meta_n = np.zeros(10); self.meta_k = np.zeros(10); self._raw_pred = None
        # A LAW ACROSS KINDS (OBS 5.74; IDEA.md "reasoning by structure", a first step): from all its past cases MU learns
        # how the needed level grows with how a thing FELT (log need = a + b log feel). Cases can only interpolate; the law
        # extrapolates: a kettlebell that feels heavier than anything ever lifted is expected to need more than anything
        # ever used. It enters the plan as one more "case", weighted by how unlike anything ever felt this object feels,
        # so within experience it is silent. (law_fill, which also let the law fill what past cases never showed, was
        # tried and dropped: OBS 5.74.)
        self.law_on = law or law_fill; self.law_fill = law_fill
        # NO FUTILE ATTEMPTS (OBS 5.74): the protocol has no "give up" — an object is attempted until it holds, breaks or K
        # attempts are used. The plan values a continuation as if MU could stop for free once nothing looks good (so a
        # slip is never worth less than a break), and then a grip that CANNOT hold (every case MU is weighing slipped
        # there) looked cheap: "try 3 N, then stop". A stuck MU crept up from the bottom (3 -> 5 -> 10 -> 20 N on a
        # kettlebell whose look-alike had already slipped at 20 N). With `forced`, a grip MU believes cannot hold is never
        # chosen while some grip might; the stuck jump skips such grips too. (Charging the forced attempts in the plan
        # instead made a break look like an escape: 81 breaks in a 300-object life.)
        self.forced = forced
        self._law_cache = (-1, None); self.law_used = 0; self.law_outside = 0; self._feel_arr = np.zeros(0)
        self.last_pred = None

    def start_object(self, app):
        super().start_object(app)
        self.rec_pain = []
        self.felt["touch"] = None; self.felt["touch_bound"] = False
        self.words_now = set()

    def hear(self, words):
        """Words said about the object in hand (by the parent, or written on it)."""
        self.words_now |= set(words)

    def observe(self, kind, F, felt):
        out = super().observe(kind, F, felt)
        self.rec_pain.append(float(felt.get("pain", 0.0)))
        if self.touch_on and kind == "grasp" and self._raw_pred is not None:   # metacognition: remember how it went
            b = min(int(self._raw_pred * 10), 9); self.meta_n[b] += 1; self.meta_k[b] += float(out == "held")
            self._raw_pred = None
        if self.touch_on and kind == "probe":                  # how it resisted the gentle test (or pulled on the arm)
            hf, ld = float(felt.get("heft") or 0.0), float(felt.get("load") or 0.0)
            self.felt["touch"] = hf or ld
            self.felt["touch_bound"] = bool(felt.get("heft_bound", 0.0))
            if self.body_schema and ld > 0:
                if hf > 0:                                      # it lifted: the rest of the pull is MU's own arm
                    self.own_n += 1; self.own_pull += (ld - hf - self.own_pull) / self.own_n
                elif self.own_n >= 3:                           # it did not lift: at least (pull - own arm) heavy
                    self.felt["touch"] = max(ld - self.own_pull, 0.01); self.felt["touch_bound"] = True
                else:                                           # MU does not yet know its own arm: no reading
                    self.felt["touch"] = None
        return out

    def _ex_felt_lik(self, fo):
        L = super()._ex_felt_lik(fo)
        if self.touch_on:
            t, tb = self.felt.get("touch"), bool(self.felt.get("touch_bound")) and self.feel_bounds
            if self.feel_load:
                to, fb = self._feel_b(fo)
            else:
                to, fb = fo.get("touch"), bool(fo.get("touch_bound")) and self.feel_bounds
            if t is not None and to is not None:                # felt alike = alike
                L *= float(self._feel_sim(t, to, tb, fb))
        return L

    def _sigma(self):
        """The felt-alike width (log units). feel_sigma = "law": two feels are alike when MU's own law across kinds
        (log need = a + b log feel) says their needs differ by less than half a level step: 0.17 / b, in [0.17, 0.5].
        Where feel decides the need (press, b ~ 0.85) MU tells feels apart finely; where something unfelt also decides
        it (grasp: friction, b ~ 0.45) coarsely, so a wet brick of another weight still counts as a wet brick. Before
        the law exists: 0.25. A number: that width."""
        if self.feel_sigma == "law":
            fit = self._law() if self.law_on else None
            return float(np.clip(0.17 / fit["b"], 0.17, 0.5)) if fit else 0.25
        return self.feel_sigma

    def _remap_choice(self):
        """The re-mapping jump: plan from the past cases of any kind that this object's behaviour so far does not
        contradict (and the law's case, beyond experience), weighted by trust x how alike they felt; no looks."""
        grasps = [r for r in self.rec if not r[2]]
        n = len(self.exemplars)
        if not grasps or n == 0:
            return None
        T = np.ones(n); k = min(n, len(self.ex_trust)); T[:k] = np.asarray(self.ex_trust[:k], float)
        cand = []
        for i in range(n):
            if T[i] <= 0.05:
                continue
            v = self._case_verdict(self.exemplars[i][1], grasps)
            if v == 0.0:
                continue                                       # this past thing would have behaved otherwise
            cand.append((i, T[i] * (1.0 if v == 1.0 else 0.5) * self._ex_felt_lik(self.ex_felt[i])))
        cand = sorted([c for c in cand if c[1] > 1e-6], key=lambda c: -c[1])[: self.max_ex]
        if not cand:
            return None
        idx = [i for i, _ in cand]; PB, PH = self._ex_rows(idx)
        w = np.array([wi for _, wi in cand], float); w = w / w.sum()
        Q = self._plan(w, PB, PH, self.lo, max(self.K - self.used, 1))
        if not np.isfinite(Q).any():
            return None
        self.remapped += 1
        return float(FORCES[int(np.argmax(Q))])

    def _feel_b(self, f):
        """(reading, is it only a lower bound) for a past or present case: its exact probe touch, else the reading taken
        while acting on it successfully (exact), else a bound touch (with feel_bounds); OBS 5.71 semantics without."""
        t, tb = f.get("touch"), bool(f.get("touch_bound")) and self.feel_bounds
        if t and t > 0 and not tb:
            return float(t), False
        ld = f.get("load")
        if ld and ld > 0:
            return float(ld), False
        if t and t > 0:
            return float(t), True
        return None, False

    def _feel_sim(self, t, f, tb=False, fb=None):
        """How alike two felt readings are (1 = the same): within half a level step in log units (feel_sigma), else
        OBS 5.71's Gaussian of a quarter of the reading's size. tb / fb: this reading / the past ones are only lower bounds
        (feel_bounds): a bound disagrees only with a reading clearly below it; two bounds always agree."""
        f = np.asarray(f, float)
        sig = self._sigma()
        if sig and t > 0:
            d = np.log(t) - np.log(np.maximum(f, 1e-6))             # > 0: this reading is above the past one
            if self.feel_bounds:
                fb = np.zeros(f.shape, bool) if fb is None else np.asarray(fb, bool)
                d = np.where(fb, 0.0, np.maximum(d, 0.0)) if tb else np.where(fb, np.minimum(d, 0.0), d)
            return np.exp(-d ** 2 / (2 * sig ** 2))
        s = 0.25 * np.maximum(np.maximum(np.abs(f), abs(t)), 0.02)
        return np.exp(-(t - f) ** 2 / (2 * s * s))

    def _look_alikes(self):
        la = super()._look_alikes()
        t = self.felt.get("touch") if (self.remap and self.touch_on) else None
        self.last_doubt = 0.0
        if not t or not la:
            return la
        n = len(self.ex_felt)
        while len(self._feelv_arr) < n:                          # every past case's reading and whether it was a bound
            v, b = self._feel_b(self.ex_felt[len(self._feelv_arr)])
            self._feelv_arr = np.r_[self._feelv_arr, v if v else np.nan]; self._feelb_arr = np.r_[self._feelb_arr, b]
        F, FB = self._feelv_arr[:n], self._feelb_arr[:n]
        T = np.ones(n); k = min(n, len(self.ex_trust)); T[:k] = np.asarray(self.ex_trust[:k], float)
        tb = bool(self.felt.get("touch_bound")) and self.feel_bounds
        lik = lambda idx: self._feel_sim(t, F[idx], tb, FB[idx])
        il = np.array([i for i, _ in la]); wl = np.array([w for _, w in la], float); fl = F[il]
        ok = np.isfinite(fl)
        allok = np.isfinite(F) & (T > 0.05)
        if ok.sum() < 2 or allok.sum() < 5:
            return la
        pL = float((wl[ok] * lik(il[ok])).sum() / wl[ok].sum())           # this feel, if it is what it looks like
        pF = float(lik(np.flatnonzero(allok)).mean())                     # this feel, if it is like anything ever felt
        d = 0.1 * pF / (0.1 * pF + 0.9 * pL + 1e-12)
        self.last_doubt = d
        if d < 0.2:
            return la
        ia = np.flatnonzero(allok); S = lik(ia) * T[ia]
        top = [(int(i), float(sv)) for i, sv in zip(ia[np.argsort(-S)[: self.max_ex]], np.sort(S)[::-1][: self.max_ex]) if sv > 0.05]
        if not top:
            return la
        tot = sum(sv for _, sv in top); W = float(wl.sum())
        merged = {int(i): float(w) * (1 - d) for i, w in la}
        for i, sv in top:
            merged[i] = merged.get(i, 0.0) + d * W * sv / tot
        return sorted(merged.items(), key=lambda x: -x[1])

    def _feel(self, f):
        """How a thing felt: the gentle probe's resistance (touch), else the weight or resistance felt while acting on it.
        With feel_bounds, only exact readings (a bound says nothing about how much a thing needs)."""
        if self.feel_bounds:
            v, b = self._feel_b(f)
            return None if b else v
        t = f.get("touch") or f.get("load")
        return float(t) if t and t > 0 else None

    def _law(self):
        """MU's law across kinds, fitted on its trusted past cases: how the level a thing needs grows with how it felt,
            log need = a + b log(feel) + N(0, s^2).
        A past case only BOUNDS its need: it slipped at its highest slip and held at its lowest hold, so the need lies in
        between (and below the hold when nothing slipped). The fit is censored regression (EM with the truncated normal:
        each case counts by where its need is expected to lie, given the law and its bounds), so "gripped hard and
        held" is not mistaken for "needed hard". Kept with what an honest prediction interval needs (wider the further
        from experience). None until 8 cases span a range of feel, or if need does not grow with feel."""
        n = len(self.exemplars)
        if self._law_cache[0] == n:
            return self._law_cache[1]
        from statistics import NormalDist
        N = NormalDist()
        T = np.ones(n); k = min(n, len(self.ex_trust)); T[:k] = np.asarray(self.ex_trust[:k], float)
        X, L, U, Wn = [], [], [], []
        for i in range(min(n, len(self.ex_felt))):
            t = self._feel(self.ex_felt[i]); rec = self.exemplars[i][1]
            held = [F for F, o, pr in rec if o == "held" and not pr]
            if t and held and T[i] > 0.05:
                slips = [F for F, o, pr in rec if o == "slip" and F]
                X.append(np.log(t)); U.append(np.log(min(held))); Wn.append(T[i])
                L.append(np.log(max(slips)) if slips else np.log(FORCES[0]) - 1.0)
        fit = None
        if len(X) >= 8 and np.std(X) > 0.2:
            X, L, U, Wn = map(np.asarray, (X, L, U, Wn)); Y = (L + U) / 2; s2 = 0.25
            xm = np.average(X, weights=Wn); Sxx = float(np.sum(Wn * (X - xm) ** 2))
            for _ in range(6):                                   # EM for interval-censored regression
                ym = np.average(Y, weights=Wn)
                b = float(np.sum(Wn * (X - xm) * (Y - ym)) / Sxx); a = float(ym - b * xm)
                mu = a + b * X; sd = np.sqrt(s2)
                al, be = (L - mu) / sd, (U - mu) / sd
                Z = np.maximum(np.array([N.cdf(v) for v in be]) - np.array([N.cdf(v) for v in al]), 1e-9)
                pa, pb_ = np.array([N.pdf(v) for v in al]), np.array([N.pdf(v) for v in be])
                Y = mu + sd * (pa - pb_) / Z
                s2 = max(float(np.sum(Wn * s2 * (1 + (al * pa - be * pb_) / Z)) / Wn.sum()), 0.15 ** 2)
                s2 = min(s2, 1.0)
            if b > 0.1:
                fit = dict(a=a, b=b, s2=s2, xm=float(xm), Sxx=Sxx, nw=float(Wn.sum()))
        self._law_cache = (n, fit)
        return fit

    def _law_cdf(self, fit, t):
        """P(need <= F) per level for a thing felt at t (the law's prediction interval)."""
        from statistics import NormalDist
        N = NormalDist(); x = np.log(t)
        mu = fit["a"] + fit["b"] * x
        sp = np.sqrt(fit["s2"] * (1 + 1 / fit["nw"] + (x - fit["xm"]) ** 2 / fit["Sxx"]))
        return np.array([N.cdf(v) for v in (np.log(FORCES) - mu) / sp])

    def _ex_rows(self, idx):
        """With the law filling (law_fill): where a past case is silent about holding (between the level it slipped at
        and the one it held at), the law answers for it from how it felt — a past dumbbell held at 30 would not have held
        at 3 — instead of v2.3's uninformed "maybe" (50%)."""
        PB, PH = super()._ex_rows(idx)
        fit = self._law() if (self.law_on and self.law_fill) else None
        if fit is None:
            return PB, PH
        for r, i in enumerate(idx):
            t = self._feel(self.ex_felt[i]) if i < len(self.ex_felt) else None
            if not t:
                continue
            rec = self.exemplars[i][1]
            held = [F for F, o, pr in rec if o == "held" and not pr]; slips = [F for F, o, pr in rec if o == "slip"]
            lo_i = max(slips) if slips else 0.0; hi_i = min(held) if held else np.inf
            cdf = self._law_cdf(fit, t)
            c_lo = float(np.interp(np.log(lo_i), np.log(FORCES), cdf, left=0.0)) if lo_i > 0 else 0.0
            c_hi = float(np.interp(np.log(hi_i), np.log(FORCES), cdf, right=1.0)) if np.isfinite(hi_i) else 1.0
            silent = (FORCES > lo_i) & (FORCES < hi_i) & (FORCES > self.lo)
            if silent.any() and c_hi - c_lo > 1e-6:
                PH[r, silent] = np.clip((cdf[silent] - c_lo) / (c_hi - c_lo), 0.0, 1.0)
        return PB, PH

    def _feel_break(self):
        """P(break) per level for a thing of this object's felt class (v2.5's law, OBS 5.59: fragility goes with feel —
        with v2.4's safety floor inside the class); all experience while the class is unknown."""
        g = self.felt.get("gentle")
        if g is None or self.cls_n[int(g)] < 5:
            return self._pop_break()
        g = int(g); q = self.fear if self.fear else 0.5
        cb = beta_upper(0.5 + self.pop_w * self.cls_b[g], 0.5 + self.pop_w * self.cls_s[g], q, self.rng)
        if self.cls_b[g].any():
            floor = FORCES[int(np.argmax(self.cls_b[g] > 0))]
            cb = np.where(FORCES >= floor, float(beta_upper(0.5, 0.5, q)), cb)
        return np.maximum.accumulate(cb)

    def _law_row(self, fit, t, lo, safe):
        """What the law says about THIS object, felt at t: P(hold), P(break) per level, given what it already did."""
        cdf = self._law_cdf(fit, t)
        c_lo = float(np.interp(np.log(lo), np.log(FORCES), cdf, left=0.0)) if lo > 0 else 0.0
        ph = np.where(FORCES > lo, np.clip((cdf - c_lo) / max(1 - c_lo, 1e-9), 0, 1), 0.0)     # it already slipped at lo
        pb = self._feel_break().copy(); pb[FORCES <= safe] = 0.0
        return ph, pb

    def _beyond(self):
        """How far this object lies BEYOND experience: 0.8 x (1 - the best match of how it felt with how any trusted past
        case felt); 0 while it has not been felt. Cases and concepts interpolate; the law speaks only beyond experience.
        (Matching only the look-alikes let the law speak whenever the look-alikes happened to feel different — a never-
        seen brass weight among wooden-looking pucks — although other things had felt just like it.)"""
        t = self._feel(self.felt) if self.law_on else None
        if not t:
            return 0.0, None
        n = len(self.ex_felt)
        if len(self._feel_arr) < n:                              # every past case's feel, kept as an array
            self._feel_arr = np.r_[self._feel_arr, [self._feel(f) or np.nan for f in self.ex_felt[len(self._feel_arr):]]]
        T = np.ones(n); k = min(n, len(self.ex_trust)); T[:k] = np.asarray(self.ex_trust[:k], float)
        ok = np.isfinite(self._feel_arr[:n]) & (T > 0.05); tt = self._feel_arr[:n][ok]
        match = float(np.max(self._feel_sim(t, tt))) if len(tt) else 0.0
        return 0.8 * (1.0 - match), t

    def _law_plan(self, post, PB, PH, lo, k_left):
        """The plan with the law as one more case, weighted by how far beyond experience this object lies."""
        lam, t = self._beyond()
        fit = self._law() if lam >= 0.05 else None
        if fit is not None:
            ph, pb = self._law_row(fit, t, lo, self.safe)
            self.law_used += 1; self.law_outside += lam > 0.4
            post = np.concatenate([np.asarray(post, float) * (1 - lam), [lam]])
            PB, PH = np.vstack([PB, pb]), np.vstack([PH, ph])
        Q = super()._plan(post, PB, PH, lo, k_left)
        return self._no_futile(Q, post, PH) if self.forced else Q

    @staticmethod
    def _no_futile(Q, post, PH, eps=0.02):
        """Never a grip believed unable to hold (P(hold) < eps under everything weighed) while some grip might hold."""
        ph = np.asarray(post, float) @ np.asarray(PH, float)
        live = np.isfinite(Q) & (ph >= eps)
        if live.any() and not live[np.isfinite(Q)].all():
            Q = np.where(live, Q, -np.inf)
        return Q

    def _hold_now(self):
        """P(hold) per level as MU believes now (its look-alike cases, or its concepts if nothing looks alike)."""
        la = self._look_alikes()
        if la:
            PB, PH = self._ex_rows([i for i, _ in la]); w = self._ex_posterior(la, PB, PH)
            if w is not None:
                return np.asarray(w, float) @ PH
        post = self._posterior(self.felt, self.rec, use_felt=self.felt_on)          # the kinds + a new kind, as the rows
        PB, PH = self._decision_probs(self.felt, sample=False)
        return np.asarray(post, float) @ PH

    def _decision_probs(self, felt, sample):
        """Beyond experience, a never-seen KIND of a known feel class is as fragile as that class has been (v2.5's law;
        MU2E's concept path otherwise fears a never-seen kind like the most fragile thing ever met). Within experience
        nothing changes."""
        PB, PH = super()._decision_probs(felt, sample)
        g = felt.get("gentle")
        if self.law_on and self.feel_law and g is not None and self.cls_n[int(g)] >= 5:
            lam, _ = self._beyond()
            if lam >= 0.4:
                pbn = (1 - self.essence) * self._feel_break() + self.essence * PB[-1]
                pbn[FORCES <= self.safe] = 0.0
                PB[-1] = np.maximum.accumulate(np.minimum(PB[-1], pbn))
        return PB, PH

    def _touch_voi(self):
        """What feeling first is worth through the TOUCH: group the look-alike cases by how they felt (x1.4 bins); after the
        probe MU would know the group, so the value is the expected best plan within the group it turns out to be in,
        minus the best plan now (cases never touched stay in every group)."""
        la = self._look_alikes()
        if not la:
            return 0.0
        idx = [i for i, _ in la]
        tt = np.array([self.ex_felt[i].get("touch") if self.ex_felt[i].get("touch") is not None else np.nan for i in idx], float)
        known = np.isfinite(tt) & (tt > 0)
        if known.sum() < 2:
            return 0.0
        PB, PH = self._ex_rows(idx); w = self._ex_posterior(la, PB, PH)
        if w is None or w[known].sum() <= 0:
            return 0.0
        k_left = max(self.K - self.used, 1)
        best = lambda Q: float(max(0.0, np.max(Q))) if np.isfinite(Q).any() else 0.0
        v_now = best(self._plan(w, PB, PH, self.lo, k_left))
        bins = np.full(len(idx), np.nan); bins[known] = np.floor(np.log(tt[known]) / 0.35)
        exp_v = 0.0; wk = w[known].sum()
        for b in np.unique(bins[known]):
            m = (bins == b) | ~known
            wb = w * m
            if wb.sum() <= 0:
                continue
            exp_v += (w[known & (bins == b)].sum() / wk) * best(self._plan(wb / wb.sum(), PB, PH, self.lo, k_left))
        p_break = float(w @ PB[:, self._pi]) if FORCES[self._pi] > self.safe else 0.0
        return (1 - p_break) * exp_v - v_now

    def end_object(self, success, attempts, probes):
        n = len(self.exemplars)
        super().end_object(success, attempts, probes)
        if len(self.exemplars) > n:
            self.ex_pain.append(float(np.mean(self.rec_pain)) if self.rec_pain else 0.0)
            while len(self.ex_words) < len(self.exemplars) - 1:
                self.ex_words.append(set())
            self.ex_words.append(set(self.words_now))

    def _expected_pain(self):
        """The burn MU expects per touch of this object: what it felt on it already, else what its look-alikes did."""
        if self.rec_pain:
            return float(np.mean(self.rec_pain))
        la = self._look_alikes()
        if not la:
            return 0.0
        w = np.array([wi for _, wi in la]); p = np.array([self.ex_pain[i] if i < len(self.ex_pain) else 0.0 for i, _ in la])
        return float(w @ p / w.sum()) if w.sum() > 0 else 0.0

    def _plan(self, post, PB, PH, lo, k_left):
        pain = self.w_pain * self._expected_pain()
        if pain <= 0:
            return self._law_plan(post, PB, PH, lo, k_left)
        global ATTEMPT_COST
        saved = ATTEMPT_COST
        try:                                                     # an attempt also costs the burn it is expected to give
            globals()["ATTEMPT_COST"] = saved + pain
            return self._law_plan(post, PB, PH, lo, k_left)
        finally:
            globals()["ATTEMPT_COST"] = saved

    def _voi(self):
        v = super()._voi()
        if self.touch_on and np.isfinite(v):
            v = max(v, self._touch_voi())
        return v - self.w_pain * self._expected_pain() if np.isfinite(v) else v

    def _belief_hold(self, F):
        """MU's belief that a grip at F holds this object, with plain means (no fear)."""
        j = int(np.argmin(np.abs(FORCES - F)))
        la = self._look_alikes()
        if la:
            q = self.fear; self.fear = 0.5                       # the median instead of the feared bound for unknowns
            try:
                PB, PH = self._ex_rows([i for i, _ in la]); w = self._ex_posterior(la, PB, PH)
            finally:
                self.fear = q
            if w is not None:
                return float(w @ ((1 - PB[:, j]) * PH[:, j]))
        if self.kinds:
            post = self._posterior(self.felt, self.rec, use_felt=self.felt_on)
            pb = [self._means(k)[0] for k in self.kinds] + [np.full(NF, 0.5)]
            ph = [self._means(k)[1] for k in self.kinds] + [np.full(NF, 0.5)]
            pb, ph = np.array(pb), np.array(ph)
            pb[:, FORCES <= self.safe] = 0.0; ph[:, FORCES <= self.lo] = 0.0
            return float(post @ ((1 - pb[:, j]) * ph[:, j]))
        return 0.25

    def _belief_break(self, F, plain: bool = True):
        """MU's belief that a grip at F BREAKS this object, with plain means (what a watching parent foresees); with
        plain=False, its cautious (fear-shaped) belief — what a parent WARNS about when it names a thing (OBS 5.72)."""
        if F <= self.safe:
            return 0.0
        j = int(np.argmin(np.abs(FORCES - F)))
        la = self._look_alikes()
        if la:
            q = self.fear; self.fear = 0.5 if plain else self.fear
            try:
                PB, PH = self._ex_rows([i for i, _ in la]); w = self._ex_posterior(la, PB, PH)
            finally:
                self.fear = q
            if w is not None:
                return float(w @ PB[:, j])
        if self.kinds:
            post = self._posterior(self.felt, self.rec, use_felt=self.felt_on)
            pb = np.array([self._means(k)[0] for k in self.kinds] + [np.full(NF, 0.5)])
            pb[:, FORCES <= self.safe] = 0.0
            return float(post @ pb[:, j])
        return 0.5

    def choose(self):
        if (self.touch_on and self.vigil and self.can_probe and not self.probed and self.felt["gentle"] is None
                and not self.rec):
            # VIGILANCE (OBS 5.71): after a surprise, feel the next look-alikes first; it fades with every look
            sims = [st * float(np.exp(-np.sum((self.app - a) ** 2) / (2 * self.sa ** 2))) for a, st in self.vigil]
            j = int(np.argmax(sims))
            if sims[j] > 0.3:
                self.vigil[j][1] *= 0.7
                self.last_pred = None
                return "probe", None
        if (self.touch_on and self.anxiety_on and self.can_probe and not self.probed and self.felt["gentle"] is None
                and not self.rec and self._anxious_check()):           # E2 v3: anxious, so check anything first
            self.last_pred = None
            return "probe", None
        kind, F = super().choose()
        self.last_pred = round(self._belief_hold(F), 3) if kind == "grasp" else None
        self._raw_pred = self.last_pred
        if self.touch_on and self.last_pred is not None:                    # metacognition: correct by its own record
            b = min(int(self.last_pred * 10), 9); n = self.meta_n[b]
            if n > 0:
                self.last_pred = round(float((n * (self.meta_k[b] / n) + 5 * self.last_pred) / (n + 5)), 3)
        return kind, F


class MU2EP(MU2EB):
    """MU-2 with emotion, body and a PARENT (IDEA.md pillar 1: "a caregiver tends the child's body when it calls, at a cost
    that grows as the child grows"; OBS 5.61).

    The child may CALL before acting on an object. The parent answers honestly with a sure, safe grip for this object (as
    a caregiver who knows the world would). A call costs the parent's attention, c(t) = c0 + c1 min(1, t / T), rising
    as the child lives t objects (co-regulation, weaning pressure). The child calls only when what the answer is worth to
    it — the value of acting with a certain, safe grip, against its best plan now — exceeds that cost, and when it is
    worth more than feeling the object itself. Nothing tells it when to call: honest calls (on new or ambiguous things,
    not on eggs) and weaning (fewer calls as it learns) must emerge. What the parent said is remembered like any other
    experience, so the child can do it alone next time (internalisation)."""

    def __init__(self, *a, parent: bool = True, c0: float = 0.04, c1: float = 0.08, T: float = 200.0, **kw):
        super().__init__(*a, **kw)
        self.parent, self.c0, self.c1, self.T = parent, c0, c1, T
        self.t_lived = 0; self.advice = None; self.called = False

    def start_object(self, app):
        super().start_object(app)
        self.advice = None; self.called = False

    def end_object(self, success, attempts, probes):
        super().end_object(success, attempts, probes)
        self.t_lived += 1

    def call_cost(self):
        return self.c0 + self.c1 * min(1.0, self.t_lived / self.T)

    def _value_now_plan(self):
        la = self._look_alikes()
        k_left = max(self.K - self.used, 1)
        best = lambda Q: float(max(0.0, np.max(Q))) if np.isfinite(Q).any() else 0.0
        if la:
            PB, PH = self._ex_rows([i for i, _ in la]); w = self._ex_posterior(la, PB, PH)
            if w is not None:
                return best(self._plan(w, PB, PH, self.lo, k_left))
        return self._value_now(self.felt, self.rec, self.lo, self.safe) if self.kinds else 0.0

    def _v_told(self, v_now):
        """What acting on the parent's answer is worth: a sure, safe grip (this parent knows the world)."""
        return 1.0 - ATTEMPT_COST - EFFORT * 10.0 - self.w_pain * self._expected_pain()

    def choose(self):
        if self.advice is not None:                              # the parent said which grip is sure and safe
            self.last_pred = 1.0
            return "grasp", float(self.advice)
        slips = sum(1 for _, out, pr in self.rec if out == "slip" and not pr)
        if self.parent and self.jump_on and slips >= 2 and not self.called and self.jumped is None:
            # stuck: the MU jump may also CALL THE PARENT (IDEA.md), chosen from felt memory of what each did when stuck
            self.jump_ab.setdefault("call", np.array([1.0, 1.0]))
            draws = {k: self.rng.beta(*v) for k, v in self.jump_ab.items()}
            self.jumped = max(draws, key=draws.get)
            if self.jumped == "call":
                self.called = True
                return "call", None
        if self.parent and not self.called and not self.rec:
            v_now = self._value_now_plan()
            v_told = self._v_told(v_now)
            heft = self._voi() if (self.can_probe and self.felt["gentle"] is None) else -np.inf
            gain = v_told - v_now
            if gain > self.call_cost() and gain - self.call_cost() > (heft - HEFT_COST if np.isfinite(heft) else gain):
                self.called = True
                return "call", None
        return super().choose()

    def observe(self, kind, F, felt):
        if kind == "call":
            self.advice = felt.get("advice")
            return "told"
        return super().observe(kind, F, felt)


class MU2EG(MU2EP):
    """MU-2 raised by the PREVIOUS GENERATION'S GROWN MU (IDEA.md pillar 1: "parent and child, across generations. Each child
    is born fresh; nothing is copied. A caregiver tends the child ... at a cost that grows as the child grows"; OBS 5.63).

    The parent is not an oracle: it is the last generation's child, grown up, advising from its own felt memory, and it
    can be wrong. So the child LEARNS HOW FAR TO TRUST IT (Harris & Corriveau 2011: children trust informants by their
    track record): an innate trust (Beta 3:1, an infant trusts its caregiver) that each followed grip advice confirms
    (held) or erodes (slipped or broke). Acting on an answer is worth trust x (a sure grip) + (1 - trust) x (its own plan).

    The parent's answer is its own next act for this object, given everything it saw the child do: "feel it first" or
    "grip at F". The parent also WATCHES (the runner, `GrownParent.warn`): before a grip it foresees will break the object
    (its own belief, against the rising cost of its attention), it steps in — a confidently wrong child does not ask, and
    this is where it most needs a parent. Either way the child does the act itself and remembers what happened as its own
    experience: nothing of the parent is copied into it.

    A warning is also a WORD (IDEA.md: "MU can be told 'hot!' and believe it before touching"): "careful — that would
    break" tells the child that fragile things exist at that force. The child believes it as far as it trusts the parent:
    the parent's foreseen P(break) x trust is added to its experience of what breaks at which force (its population
    evidence, whose gentlest breaking force is v2.4's safety floor). It does not mark this object as broken (the parent
    may be wrong about it). So a child protected from ever breaking anything still learns that breaking exists. Lesion:
    words=False (the warning only redirects the act).

    case_words (OBS 5.64): the word is ALSO kept with THIS object's memory — "this one would have broken at F", believed as
    far as the child trusts the parent (P(break) x trust from F up), unless the object itself later showed otherwise (it
    survived F). Children protected by a grown parent broke glass jars after it left (OBS 5.63: 1.18 vs 0.03 alone) because
    every glass jar in their memory had simply held at a gentle grip; with the word kept, those memories say "fragile"."""

    def __init__(self, *a, trust=(3.0, 1.0), words: bool = True, case_words: bool = False, **kw):
        super().__init__(*a, **kw)
        self.trust_ab = np.array(trust, float); self.words = words; self.case_words = case_words
        self.followed = None
        self.ex_told = []; self.told_now = []                       # per past object: [(F, belief)] the parent's warnings

    def start_object(self, app):
        super().start_object(app)
        self.followed = None; self.told_now = []

    def end_object(self, success, attempts, probes):
        n = len(self.exemplars)
        super().end_object(success, attempts, probes)
        while len(self.ex_told) < len(self.exemplars) - 1:
            self.ex_told.append([])
        if len(self.exemplars) > n:
            self.ex_told.append(list(self.told_now) if self.case_words else [])

    def _ex_rows(self, idx):
        PB, PH = super()._ex_rows(idx)
        if self.case_words and self.ex_told:
            for r, i in enumerate(idx):
                told = self.ex_told[i] if i < len(self.ex_told) else []
                if not told:
                    continue
                surv = [Fv for Fv, out, pr in self.exemplars[i][1] if out != "broke"]
                for F, w in told:
                    if not surv or F > max(surv):                       # unless it showed otherwise itself
                        m = FORCES >= F
                        PB[r, m] = np.maximum(PB[r, m], w)
            PB[:, FORCES <= self.safe] = 0.0                            # what THIS object already showed
        return PB, PH

    def trust(self):
        return float(self.trust_ab[0] / self.trust_ab.sum())

    def _v_told(self, v_now):
        sure = 1.0 - ATTEMPT_COST - EFFORT * 10.0 - self.w_pain * self._expected_pain()
        return self.trust() * sure + (1.0 - self.trust()) * v_now

    def choose(self):
        if self.advice is not None:                              # told (asked, or the parent stepped in): act on it once
            kind, F = self.advice if isinstance(self.advice, tuple) else ("grasp", self.advice)
            self.advice = None
            if kind == "probe" and not self.probed and self.felt["gentle"] is None:
                self.last_pred = None
                return "probe", None
            if kind == "grasp" and F is not None and F > self.lo:
                self.followed = float(F); self.last_pred = None
                return "grasp", float(F)
        return super().choose()

    def observe(self, kind, F, felt):
        if kind == "call" and felt.get("warned") and self.words:     # "careful, that would break": believed as far as trusted
            self.pop_b = self.pop_b + self.trust() * float(felt.get("p_break", 0.0)) * (FORCES >= felt["F_child"])
        if kind == "call" and felt.get("warned") and self.case_words:
            self.told_now.append((float(felt["F_child"]), self.trust() * float(felt.get("p_break", 0.0))))
        out = super().observe(kind, F, felt)
        if kind == "grasp" and self.followed is not None and F == self.followed:
            self.trust_ab += (1.0, 0.0) if out == "held" else (0.0, 1.0)     # the parent was right or wrong
            self.followed = None
        return out


class GrownParent:
    """The previous generation's grown MU as a parent (OBS 5.63). A frozen copy: while parenting it watches and advises
    from its own felt memory and learns nothing; it does not explore (it acts on its beliefs) and has no parent to call.
    It sees what the child sees of the object in hand (the heft, every grip and how it went)."""

    def __init__(self, adult, seed=0):
        import copy
        self.mu = copy.deepcopy(adult)
        self.mu.end_object = lambda *a, **k: None
        self.mu.thompson = False
        self.mu.parent = False
        self.mu.rng = np.random.default_rng(seed)

    def start_object(self, app):
        self.mu.start_object(app)

    def see(self, kind, F, felt):
        if kind in ("probe", "grasp"):
            self.mu.observe(kind, F, felt)

    def advise(self):
        """What it would do next with this object."""
        kind, F = self.mu.choose()
        return (kind, None) if kind == "probe" else ("grasp", float(F))

    def _Q(self):
        """Its value for each grip on this object now (its own plan, its own fear), or None."""
        m = self.mu; k_left = max(m.K - m.used, 1)
        la = m._look_alikes()
        if la:
            PB, PH = m._ex_rows([i for i, _ in la]); w = m._ex_posterior(la, PB, PH)
            if w is not None:
                Q = m._plan(w, PB, PH, m.lo, k_left)
                if np.isfinite(Q).any():
                    return Q
        if m.kinds:
            post = m._posterior(m.felt, m.rec, use_felt=m.felt_on)
            PB, PH = m._decision_probs(m.felt, sample=False)
            Q = m._plan(post, PB, PH, m.lo, k_left)
            return Q if np.isfinite(Q).any() else None
        return None

    def name(self):
        """The words the parent says about the object in hand, from its OWN felt knowledge (OBS 5.72): "fragile" if things
        like it break under a moderate grip (its belief of breaking at 14 N > 0.5), "heavy" if things like it do not
        lift in the gentle test, "hot" if things like it burned. It may be wrong; it says what it believes."""
        m = self.mu; words = set()
        try:
            if m._belief_break(10.0, plain=False) > 0.5:                 # it fears a firm grip would break it
                words.add("fragile")
            la = m._look_alikes()
            if la:
                w = np.array([wi for _, wi in la]); w = w / w.sum()
                loads = np.array([m.ex_felt[i]["load"] if m.ex_felt[i]["load"] is not None else np.nan for i, _ in la], float)
                ok = np.isfinite(loads)
                if ok.any() and float(w[ok] @ loads[ok] / w[ok].sum()) > 0.5:   # the weight it felt lifting them
                    words.add("heavy")
                pain = np.array([m.ex_pain[i] if i < len(getattr(m, "ex_pain", [])) else 0.0 for i, _ in la], float)
                if float(w @ (pain > 0)) > 0.5:
                    words.add("hot")
        except Exception:
            pass
        return words

    def warn(self, F_child, cost):
        """Step in to PROTECT: when, by its own beliefs, feeling the object first or a gentler grip is worth more than the
        child's grip by more than its attention costs (the same rising cost as a call). It does not coach a too-gentle
        child; slips are the child's to learn from. Returns what it would do instead, or None."""
        Q = self._Q()
        if Q is None:
            return None
        p = self.mu._belief_break(F_child)
        jc = int(np.argmin(np.abs(FORCES - F_child)))
        if not np.isfinite(Q[jc]):
            return None
        jb = int(np.argmax(Q)); v_grip = float(Q[jb])
        m = self.mu
        v_heft = -np.inf
        if m.can_probe and not m.probed and m.felt["gentle"] is None:
            voi = m._voi()
            if np.isfinite(voi):
                v_heft = max(0.0, v_grip) + voi - HEFT_COST
        if v_heft > v_grip and v_heft - Q[jc] > cost:
            return ("probe", None, p)
        if FORCES[jb] < F_child and v_grip - Q[jc] > cost:
            return ("grasp", float(FORCES[jb]), p)
        return None


class OracleParent:
    """A parent that knows the hidden physics (the reference ceiling for help; OBS 5.61)."""

    def __init__(self, env):
        from .mu2 import Oracle
        self.env = env; self.o = Oracle(env)

    def start_object(self, app):
        self.o.start_object(None)

    def see(self, kind, F, felt):
        pass

    def advise(self):
        return ("grasp", self.o.F)

    def warn(self, F_child, cost):
        if F_child * 1.2 >= self.env.obj.break_force and self.o.F < F_child:        # with the oracle's own margin
            return ("grasp", self.o.F, 1.0)
        return None
