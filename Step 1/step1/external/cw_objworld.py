"""An object-centric world model (ADR-E54, item 1): any number of objects, movable or fixed, one shared dynamics.

For every movable object i, its next change comes from one function of
  - its own state, without where it is (only its height, for the floor): size, orientation, velocity, spin;
  - the hand, relative to it: each fingertip's offset from i, and the command each fingertip was given;
  - every other object j, movable or fixed, as a summed message phi(j relative to i): j's offset, size, motion, and
    whether it can move (an interaction network; Battaglia et al. 2016).
Fixed objects never move. Positions enter only as differences, so the model is the same anywhere on the table, and
its predictions for a set of objects do not depend on their order. An ensemble of K such models gives the spread of
its beliefs, as the one-cube model's ensemble did.

  wm = ObjectWorld(K=5)
  d = wm(mov, fix, tips, cmd)          # mov (B, N, 16), fix (B, M, 10), tips (B, 3, 3), cmd (B, 9) -> (K, B, N, 12)
  nxt = step_objects(mov, d.mean(0))   # (B, N, 16)

Object rows follow cw_objects: movable [size 3, position 3, quaternion 4, velocity 3, spin 3], fixed [size, position,
quaternion]. The change is [position 3, rotation vector 3, velocity 3, spin 3].
"""
from __future__ import annotations

import torch
import torch.nn as nn

SZ, POS, Q, VEL, SPIN = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13), slice(13, 16)


def _mlp(i, h, o, depth=2):
    layers, d = [], i
    for _ in range(depth):
        layers += [nn.Linear(d, h), nn.SiLU()]; d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


def _qmul(a, b):
    ax, ay, az, aw = a.unbind(-1); bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def _q_from_rotvec(r):
    ang = r.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.cat([r / ang * torch.sin(ang / 2), torch.cos(ang / 2)], -1)


def _rotvec_from_q(q):
    q = torch.where(q[..., 3:4] < 0, -q, q)
    s = q[..., 0:3].norm(dim=-1, keepdim=True)
    ang = 2 * torch.atan2(s, q[..., 3:4])
    return q[..., 0:3] / s.clamp_min(1e-8) * ang


def _qconj(q):
    return torch.cat([-q[..., 0:3], q[..., 3:4]], -1)


def delta_objects(mov, mov2):
    """The change (..., N, 12) that takes movable objects mov to mov2: step_objects(mov, delta_objects(mov, mov2))
    gives mov2 back (the rotation as a rotation vector)."""
    return torch.cat([mov2[..., POS] - mov[..., POS], _rotvec_from_q(_qmul(mov2[..., Q], _qconj(mov[..., Q]))),
                      mov2[..., VEL] - mov[..., VEL], mov2[..., SPIN] - mov[..., SPIN]], -1)


def step_objects(mov, d):
    """The movable objects after a change d (..., N, 12): positions, velocities and spins add; orientations rotate."""
    q = _qmul(_q_from_rotvec(d[..., 3:6]), mov[..., Q])
    return torch.cat([mov[..., SZ], mov[..., POS] + d[..., 0:3], q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8),
                      mov[..., VEL] + d[..., 6:9], mov[..., SPIN] + d[..., 9:12]], -1)


def _rotate(q, v, inverse=False):
    """v rotated by the unit quaternions q (x, y, z, w), or by their inverse."""
    qv, w = q[..., 0:3], q[..., 3:4]
    if inverse:
        qv = -qv
    t = 2 * torch.cross(qv, v, dim=-1)
    return v + w * t + torch.cross(qv, t, dim=-1)


def box_sdf(p, obj):
    """Signed distance (...,) of points p (..., 3) from boxes obj (..., >= 10: size, position, quaternion), negative
    inside, and the outward unit normal at the nearest face (..., 3), both in the world frame."""
    half, c, q = obj[..., SZ] / 2, obj[..., POS], obj[..., Q]
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    pl = _rotate(q, p - c, inverse=True)
    d = pl.abs() - half
    out = d.clamp_min(0); d_out = out.norm(dim=-1)
    sd = d_out + d.max(-1).values.clamp_max(0)
    sgn = torch.where(pl >= 0, 1.0, -1.0)
    n_out = sgn * out / d_out.clamp_min(1e-9)[..., None]
    n_in = torch.zeros_like(pl).scatter(-1, d.argmax(-1, keepdim=True), 1.0) * sgn
    return sd, _rotate(q, torch.where((d_out > 0)[..., None], n_out, n_in))


class ObjectWorld(nn.Module):
    """K interaction networks over the objects (see the module's docstring)."""

    D_SELF, D_HAND, D_PAIR = 3 + 1 + 4 + 3 + 3, 9 + 9, 3 + 3 + 3 + 3 + 1

    def __init__(self, K=5, h=128, m=64):
        super().__init__()
        self.K = K
        self.phi = nn.ModuleList([_mlp(self.D_PAIR, m, m) for _ in range(K)])
        self.f = nn.ModuleList([_mlp(self.D_SELF + self.D_HAND + m, h, 12) for _ in range(K)])
        self.register_buffer("scale", torch.ones(12))       # the change's scale per component (set from data)
        for name, n in (("own", self.D_SELF), ("hand", self.D_HAND), ("pair", self.D_PAIR)):   # input normalizers
            self.register_buffer(f"mu_{name}", torch.zeros(n)); self.register_buffer(f"sd_{name}", torch.ones(n))

    @torch.no_grad()
    def fit_norm(self, mov, fix, tips, cmd, d=None):
        """Input normalizers (and the change's scale) from a sample of transitions; each argument may be a list, one
        entry per task (their object counts differ)."""
        L = (lambda x: x if isinstance(x, (list, tuple)) else [x])
        own, hand, pr = [], [], []
        for mv, fx, tp, cm in zip(L(mov), L(fix), L(tips), L(cmd)):
            o, h, p, mk = self.features(mv, fx, tp, cm, raw=True)
            own.append(o.flatten(0, -2)); hand.append(h.flatten(0, -2))
            if p.shape[-2]:
                pr.append(p[mk.expand_as(p) > 0].view(-1, self.D_PAIR))
        for name, x in (("own", torch.cat(own)), ("hand", torch.cat(hand)), ("pair", torch.cat(pr) if pr else None)):
            if x is not None and len(x) > 1:
                getattr(self, f"mu_{name}").copy_(x.mean(0)); getattr(self, f"sd_{name}").copy_(x.std(0).clamp_min(1e-4))
        if d is not None:
            dd = torch.cat([x.flatten(0, -2) for x in L(d)])
            self.scale.copy_(dd.std(0).clamp_min(1e-4))

    def features(self, mov, fix, tips, cmd, raw=False):
        """Per movable object: self (B, N, 14), hand (B, N, 18), pairs (B, N, N + M, 13), normalized unless raw, and
        the pair mask."""
        B, N = mov.shape[:2]
        p = mov[..., POS]
        own = torch.cat([mov[..., SZ], p[..., 2:3], mov[..., Q], mov[..., VEL], mov[..., SPIN]], -1)
        hand = torch.cat([(tips[:, None, :, :] - p[:, :, None, :]).flatten(-2), cmd[:, None, :].expand(B, N, 9)], -1)
        others_p = torch.cat([p, fix[..., POS]], 1)                                       # (B, N + M, 3)
        others_s = torch.cat([mov[..., SZ], fix[..., SZ]], 1)
        others_v = torch.cat([mov[..., VEL], torch.zeros_like(fix[..., POS])], 1)
        moves = torch.cat([torch.ones_like(p[..., :1]), torch.zeros_like(fix[..., :1])], 1)
        T = others_p.shape[1]
        pair = torch.cat([others_p[:, None] - p[:, :, None], others_s[:, None].expand(B, N, T, 3),
                          mov[..., SZ][:, :, None].expand(B, N, T, 3), others_v[:, None] - mov[..., VEL][:, :, None],
                          moves[:, None].expand(B, N, T, 1)], -1)
        mask = torch.ones(B, N, T, 1, device=mov.device)
        mask[:, torch.arange(N), torch.arange(N)] = 0                                      # not itself
        if not raw:
            own, hand = (own - self.mu_own) / self.sd_own, (hand - self.mu_hand) / self.sd_hand
            pair = (pair - self.mu_pair) / self.sd_pair
        return own, hand, pair, mask

    def forward(self, mov, fix, tips, cmd):
        own, hand, pair, mask = self.features(mov, fix, tips, cmd)
        out = []
        for k in range(self.K):
            msg = (self.phi[k](pair) * mask).sum(-2)                                       # (B, N, m)
            out.append(self.f[k](torch.cat([own, hand, msg], -1)) * self.scale)
        return torch.stack(out)                                                           # (K, B, N, 12)

    def forward_each(self, mov, fix, tips, cmd):
        """Member k on its own input k (each argument (K, B, ...)): (K, B, N, 12), for imagining one trajectory per
        member at the cost of one forward (planning that averages costs over members, PETS-style)."""
        out = []
        for k in range(self.K):
            own, hand, pair, mask = self.features(mov[k], fix[k], tips[k], cmd[k])
            msg = (self.phi[k](pair) * mask).sum(-2)
            out.append(self.f[k](torch.cat([own, hand, msg], -1)) * self.scale)
        return torch.stack(out)

    def loss(self, mov, fix, tips, cmd, d_true):
        """Mean squared error of every member, in units of the change's own scale."""
        d = self.forward(mov, fix, tips, cmd)
        return (((d - d_true[None]) / self.scale) ** 2).mean()


class HandWorld(nn.Module):
    """The body (ADR-E54; OBS 5.152): how one's own fingertips answer a command, learned from play's record (tips,
    command, next tips), K members. Per fingertip: its command, its height, the other tips relative to it and their
    commands, and a summed message from every object (its position, size and orientation relative to the tip, the
    tip's signed distance to it and that face's normal, its velocity, whether it moves). Output: the tip's change (3).
    Imagined with it, the hand lags, stops at faces, sticks where it squeezes and is carried by what it holds, as the
    real one does; imagined kinematic (the tip goes where commanded), a plan could keep "lowering its grip" against a
    face that friction held (picking, OBS 5.152)."""

    D_SELF, D_OBJ = 3 + 1 + 6 + 6, 3 + 3 + 4 + 1 + 3 + 3 + 1
    OTHERS = ((1, 2), (2, 0), (0, 1))

    def __init__(self, K=3, h=128, m=64):
        super().__init__()
        self.K = K
        self.phi = nn.ModuleList([_mlp(self.D_OBJ, m, m) for _ in range(K)])
        self.f = nn.ModuleList([_mlp(self.D_SELF + m, h, 3) for _ in range(K)])
        self.register_buffer("scale", torch.ones(3))
        for name, n in (("own", self.D_SELF), ("obj", self.D_OBJ)):
            self.register_buffer(f"mu_{name}", torch.zeros(n)); self.register_buffer(f"sd_{name}", torch.ones(n))

    def features(self, mov, fix, tips, cmd, raw=False):
        """Per fingertip: self (B, 3, 16) and object messages' inputs (B, 3, N + M, 18), normalized unless raw."""
        B = tips.shape[0]; c = cmd.view(B, 3, 3)
        rel = torch.stack([torch.cat([tips[:, j] - tips[:, i] for j in o], -1) for i, o in enumerate(self.OTHERS)], 1)
        oc = torch.stack([torch.cat([c[:, j] for j in o], -1) for o in self.OTHERS], 1)
        own = torch.cat([c, tips[..., 2:3], rel, oc], -1)
        objs = torch.cat([mov[..., :10], fix[..., :10]], 1)                                  # (B, T, 10)
        vel = torch.cat([mov[..., VEL], torch.zeros_like(fix[..., POS])], 1)
        moves = torch.cat([torch.ones_like(mov[..., :1]), torch.zeros_like(fix[..., :1])], 1)
        T = objs.shape[1]
        ob = objs[:, None].expand(B, 3, T, 10); tp = tips[:, :, None].expand(B, 3, T, 3)
        sd, n = box_sdf(tp, ob)
        pair = torch.cat([ob[..., POS] - tp, ob[..., SZ], ob[..., Q], sd[..., None], n,
                          vel[:, None].expand(B, 3, T, 3), moves[:, None].expand(B, 3, T, 1)], -1)
        if not raw:
            own, pair = (own - self.mu_own) / self.sd_own, (pair - self.mu_obj) / self.sd_obj
        return own, pair

    @torch.no_grad()
    def fit_norm(self, mov, fix, tips, cmd, dt=None):
        """Input normalizers (and the change's scale) from samples; each argument may be a list, one entry per task."""
        L = (lambda x: x if isinstance(x, (list, tuple)) else [x])
        own, pr = [], []
        for mv, fx, tp, cm in zip(L(mov), L(fix), L(tips), L(cmd)):
            o, p = self.features(mv, fx, tp, cm, raw=True)
            own.append(o.flatten(0, -2))
            if p.shape[-2]:
                pr.append(p.flatten(0, -2))
        for name, x in (("own", torch.cat(own)), ("obj", torch.cat(pr) if pr else None)):
            if x is not None and len(x) > 1:
                getattr(self, f"mu_{name}").copy_(x.mean(0)); getattr(self, f"sd_{name}").copy_(x.std(0).clamp_min(1e-4))
        if dt is not None:
            self.scale.copy_(torch.cat([x.flatten(0, -2) for x in L(dt)]).std(0).clamp_min(1e-4))

    def forward(self, mov, fix, tips, cmd):
        own, pair = self.features(mov, fix, tips, cmd)
        out = []
        for k in range(self.K):
            msg = self.phi[k](pair).sum(-2) if pair.shape[-2] else torch.zeros(*own.shape[:-1], self.phi[k][-1].out_features,
                                                                               device=own.device)
            out.append(self.f[k](torch.cat([own, msg], -1)) * self.scale)
        return torch.stack(out)                                                           # (K, B, 3, 3)

    def forward_each(self, mov, fix, tips, cmd, k_of=None):
        """One trajectory per world-model member (inputs (K', B, ...)): hand member k_of(j) on input j: (K', B, 3, 3)."""
        out = []
        for j in range(mov.shape[0]):
            k = j % self.K if k_of is None else k_of(j)
            own, pair = self.features(mov[j], fix[j], tips[j], cmd[j])
            msg = self.phi[k](pair).sum(-2) if pair.shape[-2] else torch.zeros(*own.shape[:-1], self.phi[k][-1].out_features,
                                                                               device=own.device)
            out.append(self.f[k](torch.cat([own, msg], -1)) * self.scale)
        return torch.stack(out)

    def loss(self, mov, fix, tips, cmd, dt_true):
        return (((self.forward(mov, fix, tips, cmd) - dt_true[None]) / self.scale) ** 2).mean()
