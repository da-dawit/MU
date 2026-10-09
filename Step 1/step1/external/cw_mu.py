"""MU on CausalWorld (OBS 5.84; IDEA.md's substrate, ADR-E49): a body that learns itself and acts by imagination.

MU does not use a reward-trained policy (no PPO / SAC / policy gradient). It learns, from its own experience, a neural
BODY-AND-WORLD MODEL: how its 9 joints move its three fingertips and how its fingertips move the cube. It acts by
IMAGINATION: for every robot, thousands of candidate finger plans are rolled out inside the model on the GPU and refined
(cross-entropy method); the first move of the best plan is executed, then MU imagines again (model-predictive control).
What matters is the task's own need: fingertips to the cube, the cube to its goal.

  ENSEMBLE    K networks, each predicting the next state as mean + variance (a probabilistic ensemble); their
              disagreement is what MU does not know.
  IMAGINE     CEM over H-step sequences of fingertip-target moves; every candidate is rolled out through the ensemble
              (each member a different imagined future, TS-inf), costs summed, the elite refit.

State (from CausalWorld's structured observation, unnormalized): joint positions (9), joint velocities (9), fingertip
positions (9), cube position (3), orientation (4, xyzw), linear (3) and angular (3) velocity, cube size (3), goal position
(3) and orientation (4). Action: fingertip targets (9, metres), commanded as a bounded move from the current fingertips.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

# observation layout (CausalWorld pushing, structured; see OBS 5.84 / the API notes)
JP, JV, TIP = slice(1, 10), slice(10, 19), slice(19, 28)
CSIZE, CPOS, CQ, CV, CW = slice(29, 32), slice(32, 35), slice(35, 39), slice(39, 42), slice(42, 45)
GPOS, GQ = slice(49, 52), slice(52, 56)
LOW = np.array([-0.5, -0.5, 0.0] * 3, np.float32); HIGH = np.array([0.5, 0.5, 0.5] * 3, np.float32)
STEP_MAX = 0.02                                   # the largest fingertip move per control step (m)


def dyn_state(O):
    """The part of the observation the dynamics act on: joints, fingertips, the cube (pose, velocities, size)."""
    O = np.atleast_2d(O)
    return np.concatenate([O[:, JP], O[:, JV], O[:, TIP], O[:, CPOS], O[:, CQ], O[:, CV], O[:, CW], O[:, CSIZE]], 1)


# indices inside dyn_state
D_JP, D_JV, D_TIP, D_CPOS, D_CQ, D_CV, D_CW, D_SIZE = (slice(0, 9), slice(9, 18), slice(18, 27), slice(27, 30),
                                                    slice(30, 34), slice(34, 37), slice(37, 40), slice(40, 43))
NS = 43                                           # state size
NP = 40                                           # what is predicted (everything but the cube's size)


class Ensemble(nn.Module):
    """K MLPs in one batched module: (K, B, in) -> mean, log-variance of the state change (K, B, NP)."""

    def __init__(self, k=5, n_in=NS + 9, n_out=NP, h=512, layers=4):
        super().__init__()
        self.k = k
        dims = [n_in] + [h] * layers + [2 * n_out]
        self.W = nn.ParameterList(); self.b = nn.ParameterList()
        for a, c in zip(dims[:-1], dims[1:]):
            w = torch.empty(k, a, c); [nn.init.trunc_normal_(w[i], std=1 / np.sqrt(a)) for i in range(k)]
            self.W.append(nn.Parameter(w)); self.b.append(nn.Parameter(torch.zeros(k, 1, c)))
        self.max_lv = nn.Parameter(torch.ones(1, 1, n_out) * 0.5); self.min_lv = nn.Parameter(-torch.ones(1, 1, n_out) * 10)
        self.register_buffer("mu_in", torch.zeros(n_in)); self.register_buffer("sd_in", torch.ones(n_in))
        self.register_buffer("mu_out", torch.zeros(n_out)); self.register_buffer("sd_out", torch.ones(n_out))

    def forward(self, x):                          # x: (K, B, in), raw units
        h = (x - self.mu_in) / self.sd_in
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            h = torch.baddbmm(b, h, w)
            if i < len(self.W) - 1:
                h = torch.nn.functional.silu(h)
        mu, lv = h.chunk(2, -1)
        lv = self.max_lv - torch.nn.functional.softplus(self.max_lv - lv)
        lv = self.min_lv + torch.nn.functional.softplus(lv - self.min_lv)
        return mu, lv                              # normalized state change

    def predict(self, s, a):
        """(K, B, NS) state, (K, B, 9) fingertip targets -> next state (K, B, NS), using the mean change."""
        x = torch.cat([s, a - s[..., D_TIP]], -1)  # the command relative to where the fingertips are
        mu, _ = self(x)
        d = mu * self.sd_out + self.mu_out
        nxt = s.clone()
        nxt[..., :NP] = s[..., :NP] + d
        q = nxt[..., D_CQ]; nxt[..., D_CQ] = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return nxt


def fit_normalizers(model, S, A, S2, dev):
    X = np.concatenate([S, A - S[:, D_TIP]], 1); Y = (S2 - S)[:, :NP]
    for name, v in (("mu_in", X.mean(0)), ("sd_in", X.std(0) + 1e-6), ("mu_out", Y.mean(0)), ("sd_out", Y.std(0) + 1e-6)):
        getattr(model, name).copy_(torch.as_tensor(v, dtype=torch.float32, device=dev))


def train(model, S, A, S2, dev, epochs=20, batch=1024, lr=1e-3, val=0.05, log=print, fresh=True):
    """Gaussian negative log-likelihood; each member sees its own bootstrap of the data. Returns validation MSE per group."""
    n = len(S); idx = np.random.permutation(n); nv = max(int(n * val), 1); vi, ti = idx[:nv], idx[nv:]
    if fresh:
        fit_normalizers(model, S[ti], A[ti], S2[ti], dev)
    T = lambda z: torch.as_tensor(z, dtype=torch.float32, device=dev)
    X = T(np.concatenate([S, A - S[:, D_TIP]], 1)); Y = T((S2 - S)[:, :NP])
    Yn = (Y - model.mu_out) / model.sd_out
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    boot = [np.random.choice(ti, len(ti)) for _ in range(model.k)]
    for ep in range(epochs):
        perm = [np.random.permutation(b) for b in boot]
        for i in range(0, len(ti), batch):
            bi = torch.as_tensor(np.stack([p[i:i + batch] for p in perm]), device=dev)
            if bi.shape[1] == 0:
                break
            mu, lv = model(X[bi]); y = Yn[bi]
            loss = (((mu - y) ** 2) * torch.exp(-lv) + lv).mean() + 0.01 * (model.max_lv.sum() - model.min_lv.sum())
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        mu, _ = model(X[vi].unsqueeze(0).expand(model.k, -1, -1))
        err = ((mu.mean(0) - Yn[vi]) ** 2).mean(0).cpu().numpy()
    groups = {"joints": err[0:18].mean(), "tips": err[18:27].mean(), "cube pos": err[27:30].mean(),
              "cube rot": err[30:34].mean(), "cube vel": err[34:40].mean()}
    log("model fit (normalized val MSE): " + ", ".join(f"{k} {v:.3f}" for k, v in groups.items()))
    return groups


def quat_angle(q1, q2):
    d = (q1 * q2).sum(-1).abs().clamp(max=1.0)
    return 2 * torch.arccos(d)


class Imagination:
    """CEM-MPC over fingertip-target moves, rolled out through the ensemble for every robot at once."""

    def __init__(self, model, dev, H=12, N=600, iters=4, elite=60, w_tip=1.0, w_goal=3.0, w_rot=0.2, w_move=0.02):
        self.m, self.dev, self.H, self.N, self.iters, self.elite = model, dev, H, N, iters, elite
        self.w = (w_tip, w_goal, w_rot, w_move)
        self.mean = None
        self.lo = torch.as_tensor(LOW, device=dev); self.hi = torch.as_tensor(HIGH, device=dev)

    def cost(self, S, goal_pos, goal_q):
        """What matters (CausalWorld's own terms): every fingertip near the cube, the cube at its goal pose."""
        w_tip, w_goal, w_rot, _ = self.w
        cube = S[..., D_CPOS]
        tips = S[..., D_TIP].reshape(*S.shape[:-1], 3, 3)
        c_tip = (tips - cube.unsqueeze(-2)).norm(dim=-1).mean(-1)
        c_goal = (cube - goal_pos).norm(dim=-1)
        c_rot = quat_angle(S[..., D_CQ], goal_q)
        return w_tip * c_tip + w_goal * c_goal + w_rot * c_rot

    @torch.no_grad()
    def plan(self, O):
        """O: (E, 56) observations -> (E, 9) fingertip targets."""
        dev, H, N, K = self.dev, self.H, self.N, self.m.k
        E = len(O)
        s0 = torch.as_tensor(dyn_state(O), dtype=torch.float32, device=dev)              # (E, NS)
        gp = torch.as_tensor(O[:, GPOS], dtype=torch.float32, device=dev); gq = torch.as_tensor(O[:, GQ], dtype=torch.float32, device=dev)
        if self.mean is None or self.mean.shape[0] != E:
            self.mean = torch.zeros(E, H, 9, device=dev)
        else:                                                                               # warm start: shift the last plan
            self.mean = torch.cat([self.mean[:, 1:], torch.zeros(E, 1, 9, device=dev)], 1)
        std = torch.full((E, H, 9), STEP_MAX * 0.6, device=dev)
        best = None
        for it in range(self.iters):
            moves = (self.mean.unsqueeze(1) + std.unsqueeze(1) * torch.randn(E, N, H, 9, device=dev)).clamp(-STEP_MAX, STEP_MAX)
            moves[:, 0] = self.mean                                                         # keep the current best
            cost = self.rollout(s0, moves, gp, gq)                                          # (E, N)
            el = cost.topk(self.elite, dim=1, largest=False).indices
            em = torch.gather(moves, 1, el[:, :, None, None].expand(-1, -1, H, 9))
            self.mean = 0.2 * self.mean + 0.8 * em.mean(1); std = 0.2 * std + 0.8 * em.std(1)
            best = em[:, 0]
        tips = s0[:, D_TIP]
        target = (tips + best[:, 0]).clamp(self.lo, self.hi)
        return target.cpu().numpy()

    def rollout(self, s0, moves, gp, gq):
        E, N, H, _ = moves.shape; K = self.m.k
        s = s0[:, None, :].expand(E, N, NS).reshape(1, E * N, NS).expand(K, -1, -1).contiguous()
        g_p = gp[:, None, :].expand(E, N, 3).reshape(1, E * N, 3); g_q = gq[:, None, :].expand(E, N, 4).reshape(1, E * N, 4)
        mv = moves.reshape(E * N, H, 9)
        total = torch.zeros(K, E * N, device=s0.device)
        for h in range(H):
            target = (s[..., D_TIP] + mv[None, :, h]).clamp(self.lo, self.hi)
            s = self.m.predict(s, target)
            total = total + self.cost(s, g_p, g_q) * (1.0 if h < H - 1 else 3.0)
        total = total + self.w[3] * (mv ** 2).sum((-1, -2))[None] / STEP_MAX ** 2
        return total.mean(0).reshape(E, N)                                                 # the mean over imagined futures
