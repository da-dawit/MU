"""Body-grounded perception and action (ADR-E23): isomorphism with the self as source domain.

Two associative memories with a FIXED update rule and no learned parameters:
  G_obj (B, P, K): for each observation plane p, what contact with it did to the body:
                   [delta energy, delta total damage, skin intensity, blocked]. K = 4.
  G_act (B, A, 2): for each action id, the displacement it produced.
Perception reads the grid re-encoded through G_obj (agent plane + K consequence channels), never
the raw type planes. The actor chooses an INTENT (a canonical displacement); the executed action id
is the one whose grounded displacement matches. Both tables re-ground from experience, so a recolored
world or relabeled actions become the same world after a few contacts / moves. The update magnitudes
(surprise about what things do) are exposed as two scalars for the mode module.

ADR-E38 part A (math/05): optional per-row UNCERTAINTY U[p] = noisy-OR(staleness, surprise), with
staleness 1-(1-q)^age and surprise m/(m+kappa). It is an input only (one more perception channel and
one more mode scalar); no loss or reward uses it. A never-touched row reads 1, a stable and recently
checked row reads ~0, and a row the agent has stopped touching drifts up — which is what lets a wrong,
avoided belief become visibly uncertain instead of silently wrong.

ADR-E45 (math/13 §2b): optional FIRST_FULL. The table is an exponential average started at 0 ("unknown"), so after
one contact a row holds only eta (30 %) of what the contact did: a burn is remembered as a mild warmth. With first_full
the row is the bias-corrected average (Kingma & Ba 2015, Adam's correction): step eta / (1 - (1 - eta)^n) after the
row's n-th update, so the first contact is believed fully, the next few are averaged, and the rate settles to eta.
An untouched row stays 0. This is a statistics fix to the memory, not a value: nothing says what is good or bad.

ADR-E46 (math/14 §2): mem_rule "bayes", the memory of the parallel emotion-memory child. Per row a Bayesian
change-point observer (Nassar et al. 2010; Adams & MacKay 2007): belief N(m, v) per channel, within-type outcome noise
r per channel estimated online, and the probability S that the row's meaning has NOT changed since its last contact.
A change REDRAWS the row's meaning from the broad prior N(0, v0) ("unknown"). At a contact: posterior change probability
Omega from the two likelihoods, then the moment-matched mixture update — effective rate Omega * k0 + (1 - Omega) * v/(v + r)
with k0 = v0/(v0 + r) ~ 1: the first contact is believed (v = v0), consistent contacts are averaged (rate ~1/n, floored
at kmin), a meaning flip is re-learned in one contact (Omega ~ 1). Between contacts
S decays by the per-step change probability q, which the parallel child's EMOTION system sets (child.em_head); the
beliefs used for perception and the gut are the predictive means S * m (a doubted belief is felt as less certain).
"""
from __future__ import annotations

import torch

from ..config import N_PLANES, N_ACTIONS

K_OBJ = 4
# canonical intents: stay, up, down, left, right  (row, col displacement)
INTENT_DISP = torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=torch.float32)


class Grounding:
    def __init__(self, B: int, device, eta_obj: float = 0.3, eta_act: float = 0.3, enabled: bool = True,
                 uncertainty: bool = False, unc_q: float = 0.002, unc_kappa: float = 0.1, unc_beta: float = 0.3,
                 unc_mode: str = "abs", unc_beta_slow: float = 0.03, unc_kappa_rel: float = 0.05,
                 perceive: str = "consequence", map_actions: bool = True, first_full: bool = False,
                 mem_rule: str | None = None, bayes_v0: float = 1.0, bayes_r0: float = 0.01, bayes_rmin: float = 0.0025,
                 bayes_kmin: float = 0.1, bayes_beta_r: float = 0.2, bayes_q: float = 1e-4):
        self.B, self.device, self.enabled = int(B), torch.device(device), bool(enabled)
        # memory rule: "ema" (fixed rate from an unknown start), "first_full" (math/13 §2b), "bayes" (math/14 §2)
        self.mem_rule = str(mem_rule) if mem_rule else ("first_full" if first_full else "ema")
        assert self.mem_rule in ("ema", "first_full", "bayes"), self.mem_rule
        self.first_full = self.mem_rule == "first_full"
        self.bayes = self.mem_rule == "bayes"
        self.v0, self.r0, self.rmin, self.kmin = float(bayes_v0), float(bayes_r0), float(bayes_rmin), float(bayes_kmin)
        self.beta_r, self.q0 = float(bayes_beta_r), float(bayes_q)
        # perceive: what the perception network sees — "consequence" (ADR-E23, default), "raw" (the object planes;
        # tables still learn, e.g. to feed the fast gut of a plain-perception control) or "both" (raw + consequence)
        assert perceive in ("consequence", "raw", "both"), perceive
        self.perceive, self.map_actions = perceive, bool(map_actions)
        self.eta_obj, self.eta_act = float(eta_obj), float(eta_act)
        self.uncertainty = bool(uncertainty) and self.enabled
        self.frozen = False           # gate V4 (math/06): a child that learns nothing, to isolate world carry-over
        self.unc_q, self.unc_kappa, self.unc_beta = float(unc_q), float(unc_kappa), float(unc_beta)
        # math/05 §6 (v2, "rel"): surprise RELATIVE to the row's own typical update size, so a belief about
        # an inherently variable object (food: nutrition regime, guarded x2, energy cap) is not read as
        # permanently surprising. "abs" is the v1 definition the first E38 sweep ran with.
        assert unc_mode in ("abs", "rel"), unc_mode
        self.unc_mode, self.unc_beta_slow, self.unc_kappa_rel = unc_mode, float(unc_beta_slow), float(unc_kappa_rel)
        self.disp = INTENT_DISP.to(self.device)
        self.reset()

    def reset(self):
        self.G_obj = torch.zeros(self.B, N_PLANES, K_OBJ, device=self.device)            # unknown until touched
        self.G_act = self.disp.clone().unsqueeze(0).repeat(self.B, 1, 1)                  # identity prior
        self.err_obj = torch.zeros(self.B, device=self.device)
        self.err_act = torch.zeros(self.B, device=self.device)
        self.age = torch.full((self.B, N_PLANES), float("inf"), device=self.device)   # steps since row update
        self.m = torch.zeros(self.B, N_PLANES, device=self.device)                      # EMA of update size
        self.ms = torch.zeros(self.B, N_PLANES, device=self.device)                     # slow EMA (v2 baseline)
        self.n = torch.zeros(self.B, N_PLANES, device=self.device)                      # updates per row (first_full)
        # bayes (math/14 §2): per-channel belief variance and outcome noise, P(no change since last contact), steps since
        self.v = torch.full((self.B, N_PLANES, K_OBJ), self.v0, device=self.device)
        self.r = torch.full((self.B, N_PLANES, K_OBJ), self.r0, device=self.device)
        self.S = torch.ones(self.B, N_PLANES, device=self.device)
        self.dt = torch.zeros(self.B, N_PLANES, device=self.device)
        self.omega = torch.zeros(self.B, device=self.device)                             # max posterior change prob, this step
        self.em_upd = torch.zeros(self.B, N_PLANES, dtype=torch.bool, device=self.device)  # rows updated this step (EM samples)
        self.em_omega = torch.zeros(self.B, N_PLANES, device=self.device)
        self.em_dt = torch.zeros(self.B, N_PLANES, device=self.device)

    def state(self):
        return dict(G_obj=self.G_obj.clone(), G_act=self.G_act.clone(), age=self.age.clone(), m=self.m.clone(), ms=self.ms.clone(),
                    err_obj=self.err_obj.clone(), err_act=self.err_act.clone(), n=self.n.clone(),
                    v=self.v.clone(), r=self.r.clone(), S=self.S.clone(), dt=self.dt.clone(), omega=self.omega.clone())

    def load(self, st):
        self.G_obj = st["G_obj"].clone(); self.G_act = st["G_act"].clone()
        for k in ("age", "m", "ms", "err_obj", "err_act", "n", "v", "r", "S", "dt", "omega"):
            if k in st:
                setattr(self, k, st[k].clone())

    @property
    def in_channels(self) -> int:
        if not self.enabled or self.perceive == "raw":
            return N_PLANES
        base = N_PLANES if self.perceive == "both" else 1
        return base + K_OBJ + int(self.uncertainty)

    def readout(self) -> torch.Tensor:
        """The beliefs that perception and the gut use. For the Bayesian memory, the predictive mean S * m: a row that
        may have changed since it was last checked is shrunk toward 'unknown' (math/14 §3). Otherwise the table."""
        return self.G_obj * self.S.unsqueeze(-1) if self.bayes else self.G_obj

    @torch.no_grad()
    def step_hazard(self, q):
        """math/14 §3: one step passes; each row's meaning may change with probability q, (B, P) or a scalar."""
        if not (self.bayes and self.enabled) or self.frozen:
            return
        q = q if torch.is_tensor(q) else torch.tensor(float(q), device=self.device)
        self.S = self.S * (1.0 - q)
        self.dt = self.dt + 1.0

    def fast_gut(self, planes: torch.Tensor) -> torch.Tensor:
        """math/13: the developed gut feeling. For each intent (stay, up, down, left, right), what the child's own
        one-contact memory says touching the thing in that cell would do to its body: (dEnergy, dDamage) -> (N, 10).
        Zero for stay, empty cells and off-grid targets. Content = experience only; nothing says what is good."""
        N, P, G, _ = planes.shape
        Gm = self.readout()[:N, 1:, :2]                                               # (N, P-1, 2)
        ag = planes[:, 0].flatten(1).argmax(1); ar, ac = ag // G, ag % G
        out = [torch.zeros(N, 2, device=planes.device)]
        idx = torch.arange(N, device=planes.device)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            r, c = ar + dr, ac + dc
            ok = ((r >= 0) & (r < G) & (c >= 0) & (c < G)).float().unsqueeze(1)
            cell = planes[idx, 1:, r.clamp(0, G - 1), c.clamp(0, G - 1)]                  # (N, P-1)
            out.append(ok * torch.einsum("np,npk->nk", cell, Gm))
        return torch.cat(out, 1)

    @property
    def n_scalars(self) -> int:
        """Extra scalars for the mode module: surprise (obj, act) [+ mean uncertainty in view] [+ change prob, bayes]."""
        return (2 + int(self.uncertainty) + int(self.bayes)) if self.enabled else 0

    def U(self, age=None, m=None) -> torch.Tensor:
        """(B, P) uncertainty in [0,1] (math/05). Plane 0 (the agent) is meaningless and set to 0."""
        age = self.age if age is None else age; m = self.m if m is None else m
        stale = 1.0 - torch.pow(torch.tensor(1.0 - self.unc_q, device=age.device), age)   # inf -> 1
        if self.unc_mode == "rel":                     # v2: excess of recent over typical update size
            x = torch.relu(m - self.ms) / (self.ms + self.unc_kappa_rel)
            surpr = x / (1.0 + x)
        else:
            surpr = m / (m + self.unc_kappa)
        u = 1.0 - (1.0 - stale) * (1.0 - surpr)
        u = u.clone(); u[:, 0] = 0.0
        return u

    def unc_in_view(self, planes: torch.Tensor, U: torch.Tensor | None = None) -> torch.Tensor:
        """(B,) mean uncertainty over the object planes present in view (0 if none)."""
        U = self.U() if U is None else U
        present = (planes[:, 1:].flatten(2).sum(-1) > 0).float()                         # (B, P-1)
        return (U[:, 1:] * present).sum(1) / present.sum(1).clamp(min=1.0)

    # ------------------------------------------------------------ perception input
    def encode(self, planes: torch.Tensor, G_obj: torch.Tensor | None = None, U: torch.Tensor | None = None) -> torch.Tensor:
        """planes (N,P,G,G) -> (N, 1+K[+1], G, G): agent plane + consequence channels [+ uncertainty map]."""
        if not self.enabled or self.perceive == "raw":
            return planes
        G = self.readout() if G_obj is None else G_obj
        cons = torch.einsum("npij,npk->nkij", planes[:, 1:], G[:, 1:])                    # exclude the agent plane
        head = planes if self.perceive == "both" else planes[:, :1]
        if not self.uncertainty:
            return torch.cat([head, cons], 1)
        if U is None and G_obj is not None and G_obj.shape[0] != self.B:
            raise ValueError("encode() got a sliced G_obj without its uncertainty rows; pass U sliced the same way")
        Uu = self.U() if U is None else U
        umap = torch.einsum("npij,np->nij", planes[:, 1:], Uu[:, 1:]).unsqueeze(1)
        return torch.cat([head, cons, umap], 1)

    # ------------------------------------------------------------ intent -> action id
    def map_intent(self, intent: torch.Tensor) -> torch.Tensor:
        if not self.enabled or not self.map_actions:
            return intent
        want = self.disp[intent]                                                            # (B,2)
        d2 = ((self.G_act - want.unsqueeze(1)) ** 2).sum(-1)                                 # (B,A)
        return d2.argmin(1)

    # ------------------------------------------------------------ learning from consequences
    @staticmethod
    def _pos(planes: torch.Tensor):
        flat = planes[:, 0].flatten(1).argmax(1); G = planes.shape[-1]
        return flat // G, flat % G

    @torch.no_grad()
    def update(self, prev_planes, prev_body, action_id, new_planes, new_body, valid: torch.Tensor):
        """valid (B,) bool: live transition within one life (not masked, not a rebirth/terminal)."""
        if not self.enabled:
            self.err_obj.zero_(); self.err_act.zero_(); return
        if self.frozen:
            return
        B, P, G, _ = prev_planes.shape
        pr, pc = self._pos(prev_planes); nr, nc = self._pos(new_planes)
        moved = valid & ((pr != nr) | (pc != nc))
        # ---- action grounding: observed displacement
        disp_obs = torch.stack([(nr - pr).float(), (nc - pc).float()], 1)                    # (B,2)
        believed = self.G_act[torch.arange(B, device=self.device), action_id]               # (B,2)
        tr = (pr.float() + believed[:, 0]).round().long().clamp(0, G - 1); tc = (pc.float() + believed[:, 1]).round().long().clamp(0, G - 1)
        # believed-target cell: blocked estimate from G_obj, healthy body -> a zero displacement is informative
        blocked_est = (prev_planes[torch.arange(B, device=self.device), 1:, tr, tc] * self.G_obj[:, 1:, 3]).sum(1)  # (B,)
        healthy = prev_body[:, 1:5].max(1).values < 0.3
        upd_act = moved | (valid & healthy & (blocked_est < 0.5))
        delta_a = torch.where(upd_act.unsqueeze(1), disp_obs - believed, torch.zeros_like(believed))
        self.err_act = delta_a.norm(dim=1)
        self.G_act[torch.arange(B, device=self.device), action_id] += self.eta_act * delta_a
        # ---- object grounding: what the target cell did to the body
        # target = where we ended up if we moved, else the believed target (bump / blocked / failed)
        tr2 = torch.where(moved, nr, tr); tc2 = torch.where(moved, nc, tc)
        present = prev_planes[torch.arange(B, device=self.device), :, tr2, tc2] > 0                 # (B,P)
        present[:, 0] = False
        de = new_body[:, 0] - prev_body[:, 0]
        dd = new_body[:, 1:5].sum(1) - prev_body[:, 1:5].sum(1)
        skin = new_body[:, 5:9].max(1).values
        outcome = torch.stack([de, dd, skin, (~moved).float()], 1)                            # (B,K)
        upd = present & valid.unsqueeze(1) & (present.any(1) | ~moved).unsqueeze(1)
        delta = torch.where(upd.unsqueeze(-1), outcome.unsqueeze(1) - self.G_obj, torch.zeros_like(self.G_obj))
        self.err_obj = delta.norm(dim=-1).sum(1)
        if self.bayes:                                                # math/14 §2: Bayesian change-point memory
            self._bayes_update(outcome, upd)
            return
        eta = self.eta_obj if torch.is_tensor(self.eta_obj) else float(self.eta_obj)
        if self.first_full:                                           # math/13 §2b: bias-corrected average
            self.n = self.n + upd.float()
            e = eta if torch.is_tensor(eta) else torch.tensor(eta, device=self.device)   # scalar or (B,1)
            step = torch.where(self.n > 0, e / (1.0 - torch.pow(1.0 - e, self.n)).clamp(min=1e-6), e)
            self.G_obj += step.unsqueeze(-1) * delta
        else:
            self.G_obj += (eta.unsqueeze(-1) if torch.is_tensor(eta) else eta) * delta
        if self.uncertainty:                                          # math/05: age and surprise per row
            dn = delta.norm(dim=-1)                                   # (B,P)
            self.m = torch.where(upd, (1 - self.unc_beta) * self.m + self.unc_beta * dn, self.m)
            self.ms = torch.where(upd, (1 - self.unc_beta_slow) * self.ms + self.unc_beta_slow * dn, self.ms)
            self.age = torch.where(upd, torch.zeros_like(self.age), self.age + valid.float().unsqueeze(1))

    @torch.no_grad()
    def _bayes_update(self, outcome: torch.Tensor, upd: torch.Tensor):
        """math/14 §2. outcome (B, K) what this contact did to the body; upd (B, P) the rows it informs.
        Change model: with probability h = 1 - S the row's meaning was redrawn from the broad prior N(0, v0)."""
        y = outcome.unsqueeze(1)                                                        # (B, 1, K)
        m, v, r = self.G_obj, self.v, self.r                                            # (B, P, K)
        h = (1.0 - self.S).clamp(1e-6, 1.0 - 1e-6)                                      # P(changed since last contact)
        s_nc, s_c = v + r, self.v0 + r                                                  # predictive variances
        ll_ratio = (-0.5 * (y ** 2 / s_c + torch.log(s_c))                              # log N(y; 0, v0 + r)
                    + 0.5 * ((y - m) ** 2 / s_nc + torch.log(s_nc))).sum(-1)            # - log N(y; m, v + r)
        om = torch.sigmoid(torch.log(h) - torch.log1p(-h) + ll_ratio)                   # posterior change probability
        kap, kap0 = v / s_nc, self.v0 / s_c                                             # Kalman gains: same / redrawn
        m1, m2 = m + kap * (y - m), kap0 * y                                            # posterior means
        o = om.unsqueeze(-1)
        m_new = (1 - o) * m1 + o * m2                                                   # moment-matched mixture
        v_new = (1 - o) * (1 - kap) * v + o * (1 - kap0) * self.v0 + o * (1 - o) * (m1 - m2) ** 2
        v_new = torch.maximum(v_new, (self.kmin / (1.0 - self.kmin)) * r)              # never more rigid than kmin
        r_new = (r + self.beta_r * (1 - o) * ((y - m_new) ** 2 + v_new - r)).clamp(min=self.rmin)  # within-type noise
        u = upd.unsqueeze(-1)
        self.G_obj = torch.where(u, m_new, m)
        self.v = torch.where(u, v_new, v)
        self.r = torch.where(u, r_new, r)
        zero = torch.zeros_like(om)
        self.em_upd = upd.clone()
        self.em_omega = torch.where(upd, om, zero)
        self.em_dt = torch.where(upd, self.dt, zero)
        self.omega = self.em_omega.amax(1)
        self.S = torch.where(upd, torch.ones_like(self.S), self.S)
        self.dt = torch.where(upd, zero, self.dt)
