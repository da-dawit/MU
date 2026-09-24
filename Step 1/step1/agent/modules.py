"""The four child modules (IDEA.md §4). Each is a slot with an objective, a timescale and a
narrow interface; what it represents is learned. No loss defines the mode module."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import N_PLANES, BODY_DIM, N_ACTIONS, N_SIDES

BODY_TARGET_DIM = 1 + N_SIDES + N_SIDES     # e, d[4], skin[4]  = body[0:9]
GUT_DIM = 2 * N_ACTIONS                     # (delta e, delta sum d) per action


def _orth(m: nn.Module, gain: float = np.sqrt(2)):
    nn.init.orthogonal_(m.weight, gain=gain); nn.init.zeros_(m.bias)
    return m


class Perception(nn.Module):
    """planes (N,5,G,G) -> features (N,feat). No loss of its own."""
    def __init__(self, grid: int = 10, c1: int = 16, c2: int = 32, feat: int = 128, in_ch: int = N_PLANES):
        super().__init__()
        self.conv1 = _orth(nn.Conv2d(in_ch, c1, 3))
        self.conv2 = _orth(nn.Conv2d(c1, c2, 3))
        self.fc = _orth(nn.Linear(c2 * (grid - 4) ** 2, feat))
        self.feat = feat

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(planes)); x = F.relu(self.conv2(x))
        return F.relu(self.fc(x.flatten(1)))


class BodyModel(nn.Module):
    """(f, body, action) -> next (e, d[4], skin[4]). Regression on the body's own next values.
    `gut` queries all actions and returns the predicted change in energy and total damage."""
    def __init__(self, feat: int = 128, hidden: int = 128):
        super().__init__()
        self.l1 = _orth(nn.Linear(feat + BODY_DIM + N_ACTIONS, hidden))
        self.l2 = _orth(nn.Linear(hidden, BODY_TARGET_DIM), gain=1.0)

    def forward(self, f, body, a_onehot):
        return self.l2(F.relu(self.l1(torch.cat([f, body, a_onehot], -1))))

    def loss(self, f, body, actions, next_body, mask):
        pred = self.forward(f, body, F.one_hot(actions, N_ACTIONS).to(f.dtype))
        per = F.smooth_l1_loss(pred, next_body[..., :BODY_TARGET_DIM], reduction="none").mean(-1)
        m = mask.to(f.dtype)
        return (per * m).sum() / m.sum().clamp(min=1.0)

    @torch.no_grad()
    def gut(self, f, body, depth: int = 1) -> torch.Tensor:
        """One-step consequence of every action (the 'gut feeling'). With depth > 1 the prediction is
        rolled forward through the body model itself, holding the action fixed and re-feeding the
        predicted body: a cheap imagined lookahead whose cost the world charges in energy (ADR-E35)."""
        N = f.shape[0]
        f5 = f.repeat_interleave(N_ACTIONS, 0)
        b5 = body.repeat_interleave(N_ACTIONS, 0)
        a5 = torch.eye(N_ACTIONS, dtype=f.dtype, device=f.device).repeat(N, 1)
        cur = b5
        for _ in range(max(1, int(depth))):
            pred = self.forward(f5, cur, a5)                 # (N*A, BODY_TARGET_DIM) = e, d[4], skin[4]
            nxt = cur.clone()
            nxt[:, :BODY_TARGET_DIM] = pred
            cur = nxt
        pred = pred.view(N, N_ACTIONS, BODY_TARGET_DIM)
        de = pred[:, :, 0] - body[:, 0:1]
        dd = pred[:, :, 1:1 + N_SIDES].sum(-1) - body[:, 1:1 + N_SIDES].sum(-1, keepdim=True)
        return torch.cat([de, dd], -1)                       # (N, 10)


class ModeModule(nn.Module):
    """GRU over (f, body, gut) -> h ; u = tanh(W h + c) ; z_i = (1-a_i) z_i + a_i u_i with a per-dimension
    rate (a filter bank of timescales, ADR-E21). Nothing trains u except the actor's use of z and the
    parent's use of z (IDEA §4.6)."""
    def __init__(self, feat: int = 128, gut_dim: int = GUT_DIM, hidden: int = 64, z_dim: int = 4,
                 ema=0.1, noise_std: float = 0.1, extra_in: int = 0):
        super().__init__()
        self.extra_in = int(extra_in)
        self.cell = nn.GRUCell(feat + BODY_DIM + gut_dim + self.extra_in, hidden)
        self.head = _orth(nn.Linear(hidden, z_dim), gain=1.0)
        a = torch.as_tensor(ema, dtype=torch.float32).reshape(-1)
        if a.numel() == 1:
            a = a.repeat(z_dim)
        assert a.numel() == z_dim, (a, z_dim)
        self.register_buffer("ema", a)
        self.hidden, self.z_dim, self.noise_std = hidden, z_dim, float(noise_std)

    def forward(self, f, body, gut, h, z, extra=None):
        x = torch.cat([f, body, gut], -1) if extra is None else torch.cat([f, body, gut, extra], -1)
        h2 = self.cell(x, h)
        u = torch.tanh(self.head(h2))
        a = self.ema.to(z.dtype)
        z2 = (1.0 - a) * z + a * u
        return h2, z2, u

    def initial_state(self, N: int, device=None):
        return (torch.zeros(N, self.hidden, device=device), torch.zeros(N, self.z_dim, device=device))


class ActorCritic(nn.Module):
    """Policy and value. With `sees_body=False` (ADR-E19, default) the ACTOR reads only perception
    features and z, so interoception reaches action only through z. The CRITIC always reads the
    body as well (asymmetric actor-critic): it is a training device, never deployed, and a blind
    critic only makes the policy gradient noisier without changing what the actor can do."""
    INTERO = slice(0, 1 + N_SIDES)          # energy + per-side damage: interoception (ADR-E19)

    def __init__(self, feat: int = 128, z_dim: int = 4, hidden: int = 128, sees_body: bool = False):
        super().__init__()
        self.sees_body = bool(sees_body)
        n_ext = BODY_DIM - (1 + N_SIDES)     # skin, warmth, last action, missing bits: exteroception + proprioception
        self.fc = _orth(nn.Linear(feat + (BODY_DIM if self.sees_body else n_ext) + z_dim, hidden))
        self.pi = _orth(nn.Linear(hidden, N_ACTIONS), gain=0.01)
        self.vfc = _orth(nn.Linear(feat + BODY_DIM + z_dim, hidden))
        self.v = _orth(nn.Linear(hidden, 1), gain=1.0)

    def actor_input(self, f, body, ztilde):
        if self.sees_body:
            return torch.cat([f, body, ztilde], -1)
        return torch.cat([f, body[..., 1 + N_SIDES:], ztilde], -1)   # no energy / damage

    def forward(self, f, body, ztilde):
        logits = self.pi(F.relu(self.fc(self.actor_input(f, body, ztilde))))
        value = self.v(F.relu(self.vfc(torch.cat([f, body, ztilde], -1)))).squeeze(-1)
        return logits, value


def count_params(*modules) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())
