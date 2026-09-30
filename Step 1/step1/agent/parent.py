"""Parent, ported from igen_ppo/igen_agents/agents/parent.py with two changes:
the input dimension is a constructor argument, and `sample()` accepts a live tensor so the
parent's log-probability keeps a graph into the child's bottleneck (math/03, condition 2).
Three active knobs: entropy coefficient, learning-rate scale, discount."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ENT_FLOOR, _ENT_CEIL = 0.02, 0.10   # ceiling raised per-run via set_ent_ceil(); see ADR-E28


def set_ent_ceil(x: float) -> None:
    """The entropy ceiling bounds what any learned parent can express. 0.10 was inherited from the
    original igen_ppo line; the searched winner starts at 0.133, i.e. outside it."""
    global _ENT_CEIL
    _ENT_CEIL = float(x)
_GAMMA_LO, _GAMMA_HI = 0.95, 0.999
_ETA_LO, _ETA_HI = 0.02, 0.60        # ADR-E29: belief-revision rate (grounding eta_obj)
N_KNOBS = 4
_DEFAULT_KNOBS = (0.06, 1.0, 0.97, 0.30)
VANILLA_KNOBS = (0.02, 1.0, 0.99, 0.30)


# ADR-E38 (math/06): the SHAPING lever. The parent chooses what each child meets, not how it learns.
#   food gift probability / step, hazard gift probability / step, protection (injury x (1 - pi))
_SHAPE_HI = (0.25, 0.25, 0.9)
N_SHAPE = 3
SHAPE_NEUTRAL = (0.0, 0.0, 0.0)


def shape_ranges(raw: torch.Tensor):
    return tuple(hi * torch.sigmoid(raw[..., i]) for i, hi in enumerate(_SHAPE_HI))


def inverse_shape_ranges(*vals):
    return [_logit(v / hi) for v, hi in zip(vals, _SHAPE_HI)]


def ranges(raw: torch.Tensor):
    ent = _ENT_FLOOR + (_ENT_CEIL - _ENT_FLOOR) * torch.sigmoid(raw[..., 0])
    lr = 2.0 * torch.sigmoid(raw[..., 1])
    gamma = _GAMMA_LO + (_GAMMA_HI - _GAMMA_LO) * torch.sigmoid(raw[..., 2])
    eta = _ETA_LO + (_ETA_HI - _ETA_LO) * torch.sigmoid(raw[..., 3])
    return ent, lr, gamma, eta


def _logit(p):
    p = float(np.clip(p, 1e-4, 1 - 1e-4)); return float(np.log(p / (1 - p)))


def inverse_ranges(ent, lr, gamma, eta=0.30):
    return [_logit((ent - _ENT_FLOOR) / (_ENT_CEIL - _ENT_FLOOR)), _logit(lr / 2.0),
            _logit((gamma - _GAMMA_LO) / (_GAMMA_HI - _GAMMA_LO)),
            _logit((eta - _ETA_LO) / (_ETA_HI - _ETA_LO))]


class ParentLearned(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, gru_hidden: int = 32, n_active: int = 3,
                 lever: str = "curriculum", init_shape=(0.03, 0.03, 0.2)):
        super().__init__()
        assert lever in ("curriculum", "shaping"), lever
        self.lever = lever
        self.n_knobs = N_KNOBS if lever == "curriculum" else N_SHAPE
        self._ranges = ranges if lever == "curriculum" else shape_ranges
        if lever == "shaping":
            n_active = N_SHAPE
        # Knobs beyond n_active are emitted at their MEAN (no sampling noise) and excluded from the
        # policy gradient, so a knob known to be inert cannot dilute the learning signal. Restored
        # from the original igen_ppo parent; dropping it meant the 4th knob (eta_obj), which ADR-E29
        # showed does nothing, was being sampled and credited like a live dimension.
        self.n_active = int(n_active)
        self.in_dim = int(in_dim)                    # child signal dim (+1 for gen_frac added here)
        self.enc = nn.Sequential(nn.Linear(self.in_dim + 1, hidden), nn.Tanh())
        self.gru = nn.GRUCell(hidden, gru_hidden)
        self.head = nn.Linear(gru_hidden, self.n_knobs)
        self.gru_hidden = gru_hidden
        self.log_std = nn.Parameter(torch.full((self.n_knobs,), float(np.log(0.6))))
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            self.head.bias.copy_(torch.tensor(inverse_ranges(*_DEFAULT_KNOBS) if lever == "curriculum"
                                              else inverse_shape_ranges(*init_shape)))

    def initial_state(self, B: int | None = None):
        return torch.zeros(self.gru_hidden) if B is None else torch.zeros(int(B), self.gru_hidden)

    def phi(self, x: torch.Tensor, gen_frac: float, h=None):
        """x is (in_dim,) for one shared decision, or (B, in_dim) for per-environment decisions
        (ADR-E31). h matches: (gru_hidden,) or (B, gru_hidden)."""
        batched = x.dim() == 2
        if batched:
            gf = torch.full((x.shape[0], 1), float(gen_frac), dtype=x.dtype, device=x.device)
            x = torch.cat([x, gf], dim=1)
        else:
            x = torch.cat([x, torch.tensor([gen_frac], dtype=x.dtype, device=x.device)])
        e = self.enc(x)
        if h is None:
            h = torch.zeros(e.shape[:-1] + (self.gru_hidden,), dtype=e.dtype, device=e.device)
        if batched:
            h2 = self.gru(e, h)
            return self.head(h2), h2
        h2 = self.gru(e.unsqueeze(0), h.unsqueeze(0)).squeeze(0)
        return self.head(h2), h2

    def act(self, x, gen_frac: float, h=None):
        with torch.no_grad():
            raw, h2 = self.phi(torch.as_tensor(x, dtype=torch.float32), gen_frac, h)
            knobs = self._ranges(raw)
        if raw.dim() == 2:
            return tuple(knobs), h2.detach()
        return tuple(float(v) for v in knobs), h2.detach()

    def sample(self, x: torch.Tensor, gen_frac: float, h=None):
        """x may carry a graph (child bottleneck). Returns knobs, log_prob (graph kept), mean, h.

        Shared mode  : x (in_dim,)      -> knobs are floats,   log_prob a scalar.
        Per-env mode : x (B, in_dim)    -> knobs are (B,) tensors, log_prob (B,)  [ADR-E31]
        """
        mean, h2 = self.phi(x, gen_frac, h)
        std = self.log_std.exp()
        batched = mean.dim() == 2
        noise = torch.randn(mean.shape)
        a = (mean + std * noise).detach()
        k = self.n_active
        if batched:
            a[:, k:] = mean[:, k:].detach()
            lp = (-0.5 * (((a[:, :k] - mean[:, :k]) / std[:k]) ** 2)
                  - self.log_std[:k] - 0.5 * float(np.log(2 * np.pi))).sum(dim=1)
            return tuple(self._ranges(a)), lp, mean.detach(), h2.detach()
        for i in range(k, self.n_knobs):
            a[i] = mean[i].detach()
        log_prob = (-0.5 * (((a[:k] - mean[:k]) / std[:k]) ** 2)
                    - self.log_std[:k] - 0.5 * float(np.log(2 * np.pi))).sum()
        return tuple(float(v) for v in self._ranges(a)), log_prob, mean.detach(), h2.detach()

    def policy_entropy(self):
        k = self.n_active
        return (self.log_std[:k] + 0.5 * float(np.log(2 * np.pi * np.e))).sum()


class ParentValueBaseline(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim + 1, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x, gen_frac: float):
        if x.dim() == 2:                                     # per-env baseline (ADR-E31)
            gf = torch.full((x.shape[0], 1), float(gen_frac), dtype=x.dtype, device=x.device)
            return self.net(torch.cat([x, gf], dim=1)).squeeze(-1)
        x = torch.cat([x, torch.tensor([gen_frac], dtype=x.dtype, device=x.device)])
        return self.net(x).squeeze(-1)


class ParentRandom:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def act(self, x=None, gen_frac: float = 0.0, h=None):
        return (float(self.rng.uniform(_ENT_FLOOR, _ENT_CEIL)), float(self.rng.uniform(0.5, 1.5)),
                float(self.rng.uniform(_GAMMA_LO, _GAMMA_HI)), float(self.rng.uniform(_ETA_LO, _ETA_HI))), None


class ShaperRandom:
    """Control (math/06 §4): per-env shaping drawn uniformly each window, ignoring the child."""
    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def act(self, B: int):
        return tuple(torch.as_tensor(self.rng.uniform(0, hi, B), dtype=torch.float32) for hi in _SHAPE_HI)


def reinforce_parent_generation(parent, parent_opt, baseline, baseline_opt, records,
                                disc: float = 0.8, entropy_coef: float = 1e-2) -> dict:
    """records: (log_prob, x_detached, gen_frac, window_reward). One backward; leaves in the
    child's snapshots that the log_probs depend on receive their .grad here too (math/03)."""
    if not records:
        return {}
    n = len(records)
    rewards = [float(r[3]) for r in records]
    G = [0.0] * n; acc = 0.0
    for i in reversed(range(n)):
        acc = rewards[i] + disc * acc; G[i] = acc
    xs = [r[1] for r in records]; gfs = [float(r[2]) for r in records]
    with torch.no_grad():
        V = [float(baseline(xs[i], gfs[i])) for i in range(n)]
    adv = torch.tensor([G[i] - V[i] for i in range(n)], dtype=torch.float32)
    if adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    logps = torch.stack([r[0] for r in records])
    pg_loss = -(adv.detach() * logps).mean()
    loss = pg_loss - entropy_coef * parent.policy_entropy()
    parent_opt.zero_grad(); loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(parent.parameters(), 1.0)
    parent_opt.step()
    with torch.no_grad():
        parent.log_std.clamp_(float(np.log(0.15)), float(np.log(0.9)))
    Vpred = torch.stack([baseline(xs[i], gfs[i]) for i in range(n)])
    v_loss = F.mse_loss(Vpred, torch.tensor(G, dtype=torch.float32))
    baseline_opt.zero_grad(); v_loss.backward(); baseline_opt.step()
    return dict(parent_windows=float(n), parent_mean_return=float(np.mean(G)),
                parent_pg_loss=float(pg_loss.detach()), parent_grad_norm=float(grad_norm),
                parent_log_std=[float(v) for v in parent.log_std.detach()])


class Carer(nn.Module):
    """ADR-E42 (math/10): the caregiver. Hears each child's call (never sees its body) and the child's age;
    decides per environment and per step whether to TEND (feed + soothe). Reward per decision: the child's
    immediate relief minus the cost of care, which rises with age (weaning as a pressure, not a schedule).
    mode: learned | blind (tends with probability p_blind, ignoring the call)."""
    def __init__(self, mode: str = "learned", kf: float = 0.08, kh: float = 0.05, lam=(0.005, 0.05),
                 p_blind: float = 0.25, lr: float = 3e-3, hidden: int = 16, seed: int = 0,
                 innate=(0.10, 0.80), policy: str = "mlp", n_age_bins: int = 5):
        super().__init__()
        assert mode in ("learned", "blind"), mode
        # policy "binned" (OBS 5.38): one learned log-odds per (life stage x cry/silent), each starting at the innate
        # prior, so learning to wean ADULTS cannot overwrite how INFANTS are answered. With "mlp" (E42/E43) the age
        # was one scalar into a shared net and the caregiver stopped tending infants after generation 0.
        assert policy in ("mlp", "binned"), policy
        self.policy, self.n_bins = policy, int(n_age_bins)
        self.mode, self.kf, self.kh, self.lam, self.p_blind = mode, float(kf), float(kh), tuple(lam), float(p_blind)
        self.net = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.skip = nn.Linear(3, 1, bias=False)
        self.base = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        # Innate responsiveness to crying (culturally common maternal responses to infant cry and their neural
        # signature: Bornstein et al. 2017, PNAS). A random caregiver cannot break the signalling-game
        # deadlock (OBS 5.29): it cannot learn to answer cries that carry no information, and the child cannot
        # learn informative cries nobody answers. The PRIOR sits on the parent; it keeps learning from here.
        # The child's crying is not primed at all — when to cry must be learned through its own z.
        with torch.no_grad():
            self.net[-1].weight.zero_(); self.net[-1].bias.zero_()
            p0, p1 = innate
            self.skip.weight.copy_(torch.tensor([[float(np.log(p0 / (1 - p0))), float(np.log(p1 / (1 - p1))), 0.0]]))
        p0, p1 = innate
        init = torch.tensor([float(np.log(p0 / (1 - p0))), float(np.log(p1 / (1 - p1)))]).repeat(self.n_bins)
        self.table = nn.Parameter(init.clone())                  # (bins*2,) log-odds, index = bin*2 + call
        self.btable = nn.Parameter(torch.zeros(self.n_bins * 2))  # baseline per (bin, call)
        params = ([self.table, self.btable] if self.policy == "binned"
                  else list(self.net.parameters()) + list(self.skip.parameters()) + list(self.base.parameters()))
        self.opt = torch.optim.Adam(params, lr=lr)
        self.gen = torch.Generator().manual_seed(int(seed) + 991)
        self.age = 0.0
        self.clear()

    def clear(self):
        self._x, self._t, self._r = [], [], []

    def _feat(self, call):
        c = call.float().cpu().unsqueeze(1)
        return torch.cat([1 - c, c, torch.full_like(c, self.age)], 1)

    def _idx(self, x):
        b = torch.clamp((x[:, 2] * self.n_bins).long(), 0, self.n_bins - 1)
        return b * 2 + (x[:, 1] > 0.5).long()

    def logit(self, x):
        if self.policy == "binned":
            return self.table[self._idx(x)].unsqueeze(1)
        return self.net(x) + self.skip(x)

    def baseline(self, x):
        return self.btable[self._idx(x)] if self.policy == "binned" else self.base(x).squeeze(1)

    def lam_now(self) -> float:
        return self.lam[0] + (self.lam[1] - self.lam[0]) * self.age

    @torch.no_grad()
    def act(self, call, alive):
        x = self._feat(call)
        p = torch.full((x.shape[0],), self.p_blind) if self.mode == "blind" else torch.sigmoid(self.logit(x)).squeeze(1)
        tend = (torch.rand(p.shape, generator=self.gen) < p) & alive.cpu()
        self._x.append(x); self._t.append(tend)
        return tend.to(call.device)

    def record(self, relief_p, tend):
        self._r.append(relief_p.detach().cpu().float() - self.lam_now() * tend.cpu().float())

    def update(self) -> dict:
        """REINFORCE over every (child, step) decision of the last rollout, with a learned baseline."""
        if not self._x:
            return {}
        X = torch.cat(self._x); Tn = torch.cat(self._t).float(); R = torch.cat(self._r)
        call = X[:, 1]
        out = dict(tend_rate=float(Tn.mean()),
                   tend_given_cry=float(Tn[call > 0.5].mean()) if (call > 0.5).any() else float("nan"),
                   tend_given_silent=float(Tn[call < 0.5].mean()) if (call < 0.5).any() else float("nan"),
                   parent_reward=float(R.mean()), lam=self.lam_now())
        if self.mode == "learned":
            p = torch.sigmoid(self.logit(X)).squeeze(1).clamp(1e-4, 1 - 1e-4)
            logp = Tn * torch.log(p) + (1 - Tn) * torch.log(1 - p)
            b = self.baseline(X)
            adv = (R - b).detach()
            ent = -(p * torch.log(p) + (1 - p) * torch.log(1 - p)).mean()
            loss = -(adv * logp).mean() - 1e-3 * ent + F.mse_loss(b, R)
            self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.clear()
        return out
