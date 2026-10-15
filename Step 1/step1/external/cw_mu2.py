"""MU on CausalWorld, v2 (ADR-E52; OBS 5.85). MU is Dawit Chun's idea; this is its architecture on the TriFinger robot.

No reward-trained policy, no policy gradient, no value function. MU learns how its body and the world work, and acts
by imagining.

  BODY      how the nine joints move the three fingertips toward a commanded target (a probabilistic ensemble).
  WORLD     how the fingertips' motion moves the cube, learned in the CUBE's own frame (canonical yaw, lengths in units
            of the cube's half-size): the cube is understood through what the fingers do to it, so what is learned at
            one place, angle or size carries to every other. The world model is fed the body model's own prediction of
            the fingertips' motion (body as meaning).
  FEEL      hidden physics (cube mass, floor friction, the fingers' own link masses) is a felt context z, learned per
            episode in training (an auto-decoder) and inferred online while acting by prediction error: how the world
            answers MU's touches.
  EMOTION   neuromodulation (IDEA.md): surprise, prediction error beyond the model's own expected error, raises arousal;
            arousal gates how strongly experience is written (the plasticity of z) and how boldly MU acts (risk
            aversion to the ensemble's disagreement). Frustration, a stall the model does not explain (it imagines
            progress, the world gives none), triggers the jump: MU lets go and approaches anew from other sides.
  CURIOSITY (knowing itself: "explores exactly where its knowledge is thin") in play, MU acts where its ensemble
            disagrees about the cube.
  IMAGINE   CEM model-predictive control: for every robot, hundreds of 12-step finger plans are rolled out through
            the body and world models on the GPU and refined; the first move of the best plan is executed.
"""
from __future__ import annotations

import contextlib
import gc
import itertools
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from step1.external.cw_mu import (GPOS, GQ, LOW, HIGH, STEP_MAX, dyn_state, D_JP, D_JV, D_TIP, D_CPOS, D_CQ,  # noqa
                                  D_CV, D_CW, D_SIZE, NS)


@contextlib.contextmanager
def no_gc():
    """Python's cycle collector paused while a CUDA graph records. A collection during the capture could free another
    graph (one held in a reference cycle, e.g. an old mind), which is not permitted then and invalidates the capture
    (OBS 5.142). torch.cuda.graph collects just before it starts, so nothing is left waiting."""
    on = gc.isenabled(); gc.disable()
    try:
        yield
    finally:
        if on:
            gc.enable()


DZ = 8                                            # size of the felt context
NB_IN, NB_OUT = 46, 27                            # body: features, targets
NW_IN, NW_OUT = 41, 12                            # world: features, targets


# ------------------------------------------------------------------ geometry (quaternions are x, y, z, w as PyBullet)
def qmul(a, b):
    ax, ay, az, aw = a.unbind(-1); bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def qconj(q):
    return torch.cat([-q[..., :3], q[..., 3:]], -1)


def qz(ang):
    h = ang / 2; zero = torch.zeros_like(h)
    return torch.stack([zero, zero, torch.sin(h), torch.cos(h)], -1)


def yaw_of(q):
    x, y, z, w = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def canon_yaw(q):
    """The cube's yaw folded into [-45°, 45°): a cube looks the same every quarter turn."""
    return torch.remainder(yaw_of(q) + math.pi / 4, math.pi / 2) - math.pi / 4


def q_from_rotvec(r):
    a = r.norm(dim=-1, keepdim=True)
    k = torch.where(a > 1e-6, torch.sin(a / 2) / a.clamp_min(1e-6), 0.5 - a * a / 48)
    return torch.cat([r * k, torch.cos(a / 2)], -1)


def rotvec_from_q(q):
    q = torch.where(q[..., 3:4] < 0, -q, q)
    s = q[..., :3].norm(dim=-1, keepdim=True)
    a = 2 * torch.atan2(s, q[..., 3:4])
    return q[..., :3] * torch.where(s > 1e-6, a / s.clamp_min(1e-6), 2.0 + 0 * s)


def rot(v, c, s):
    """Rotate vectors (..., 3) about z by the angle with cosine c and sine s (broadcastable to v[..., 0])."""
    x, y = v[..., 0], v[..., 1]
    return torch.stack([c * x - s * y, s * x + c * y, v[..., 2]], -1)


def _cube_symmetries():
    """The 24 rotations that map a cube onto itself, as quaternions."""
    out = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            for i in range(3):
                R[i, perm[i]] = sg[i]
            if np.linalg.det(R) < 0:
                continue
            w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
            x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
            y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
            z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
            out.append([x, y, z, w])
    return np.array(out, np.float32)


SYM = _cube_symmetries()                          # (24, 4)


def sym_angle(q, g, sym):
    """The smallest rotation (rad) taking orientation q to goal g, up to the cube's symmetry."""
    r = qmul(qconj(g), q)
    d = (r.unsqueeze(-2) * sym).sum(-1).abs().amax(-1)
    return 2 * torch.arccos(d.clamp(max=1.0))


# ------------------------------------------------------------------ features and targets
def frame(s):
    c, q = s[..., D_CPOS], s[..., D_CQ]
    yaw = canon_yaw(q)
    return c, q, yaw, torch.cos(yaw), torch.sin(yaw), s[..., D_SIZE][..., :1] / 2


def body_features(s, a):
    """The body's view: joints, fingertips, the command (target - fingertips), where the fingertips are from the cube."""
    tips = s[..., D_TIP]
    rel = (tips.unflatten(-1, (3, 3)) - s[..., D_CPOS].unsqueeze(-2)).flatten(-2)
    return torch.cat([s[..., D_JP], s[..., D_JV], tips, a - tips, rel, s[..., D_SIZE][..., :1] / 2], -1)


def body_targets(s, s2):
    return torch.cat([s2[..., D_JP] - s[..., D_JP], s2[..., D_JV], s2[..., D_TIP] - s[..., D_TIP]], -1)


def world_features(s, a, dtip):
    """The cube's view, in its own frame and its own size: where the fingertips are, how they moved, where they are
    commanded, how the cube moves and tilts, where the arena's centre and wall are."""
    c, q, yaw, co, si, h = frame(s)
    c3, s3, h3 = co[..., None], -si[..., None], h[..., None]
    rel = rot(s[..., D_TIP].unflatten(-1, (3, 3)) - c.unsqueeze(-2), c3, s3) / h3
    dt = rot(dtip.unflatten(-1, (3, 3)), c3, s3) / h3
    cmd = rot((a - s[..., D_TIP]).unflatten(-1, (3, 3)), c3, s3) / h3
    v = rot(s[..., D_CV], co, -si) / h
    w = rot(s[..., D_CW], co, -si)
    qr = qmul(qz(-yaw), q); qr = torch.where(qr[..., 3:4] < 0, -qr, qr)
    rxy = c[..., :2].norm(dim=-1, keepdim=True)
    cen = rot(torch.cat([-c[..., :2], torch.zeros_like(rxy)], -1) / (rxy + 1e-3), co, -si)[..., :2]
    return torch.cat([rel.flatten(-2), dt.flatten(-2), cmd.flatten(-2), v, w, qr, c[..., 2:3] / h, cen, rxy / 0.1], -1)


def world_targets(s, s2):
    c, q, yaw, co, si, h = frame(s)
    dpos = rot(s2[..., D_CPOS] - c, co, -si) / h
    rv = rot(rotvec_from_q(qmul(s2[..., D_CQ], qconj(q))), co, -si)
    return torch.cat([dpos, rv, rot(s2[..., D_CV], co, -si) / h, rot(s2[..., D_CW], co, -si)], -1)


def world_decode(s, out):
    c, q, yaw, co, si, h = frame(s)
    nc = c + rot(out[..., 0:3], co, si) * h
    nq = qmul(q_from_rotvec(rot(out[..., 3:6], co, si)), q)
    nq = nq / nq.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return nc, nq, rot(out[..., 6:9], co, si) * h, rot(out[..., 9:12], co, si)


# ------------------------------------------------------------------ the ensembles
class GaussEns(nn.Module):
    """K MLPs in one batched module: raw features (K, B, n_in) and felt context (K|1, B, dz) -> mean and log-variance of
    the normalized targets (K, B, n_out)."""

    def __init__(self, n_in, n_out, k=5, h=512, layers=4, dz=DZ):
        super().__init__()
        self.k, self.dz = k, dz
        dims = [n_in + dz] + [h] * layers + [2 * n_out]
        self.W, self.b = nn.ParameterList(), nn.ParameterList()
        for a, c in zip(dims[:-1], dims[1:]):
            w = torch.empty(k, a, c)
            for i in range(k):
                nn.init.trunc_normal_(w[i], std=1 / math.sqrt(a))
            self.W.append(nn.Parameter(w)); self.b.append(nn.Parameter(torch.zeros(k, 1, c)))
        self.max_lv = nn.Parameter(torch.full((1, 1, n_out), 0.5))
        self.min_lv = nn.Parameter(torch.full((1, 1, n_out), -10.0))
        for nm, n in (("mu_in", n_in), ("sd_in", n_in), ("mu_out", n_out), ("sd_out", n_out)):
            self.register_buffer(nm, torch.zeros(n) if nm.startswith("mu") else torch.ones(n))

    def forward(self, f, z=None):
        x = (f - self.mu_in) / self.sd_in
        if self.dz:
            x = torch.cat([x, z.expand(x.shape[0], -1, -1).to(x.dtype)], -1)
        outs = []                                   # one plain matmul per member: 3x the throughput of a batched bmm
        for k in range(x.shape[0] if x.shape[0] > 1 else self.k):   # (205 vs 67 TFLOPS, bf16; OBS 5.86); fewer when
                                                                       # only some members imagine (k_plan)
            h = x[k if x.shape[0] > 1 else 0]
            for i, (w, b) in enumerate(zip(self.W, self.b)):
                h = torch.addmm(b[k, 0], h, w[k])
                if i < len(self.W) - 1:
                    h = F.silu(h)
            outs.append(h)
        mu, lv = torch.stack(outs).float().chunk(2, -1)
        lv = self.max_lv - F.softplus(self.max_lv - lv)
        return mu, self.min_lv + F.softplus(lv - self.min_lv)


class BodyWorld(nn.Module):
    """split: the felt context is two felt contexts, one of the body (what MU's own fingers are like; read only by the
    body model) and one of the world (what the cube and floor are like; read only by the world model). Knowing itself
    (IDEA.md): MU tells what changed in itself from what changed in the world."""

    def __init__(self, k=5, dz=DZ, split=False, world_h=512, world_layers=4):
        super().__init__()
        self.k, self.dz, self.split = k, dz, split
        self.dzb = dz // 2 if split else dz
        self.body = GaussEns(NB_IN, NB_OUT, k, 256, 3, self.dzb)
        self.world = GaussEns(NW_IN, NW_OUT, k, world_h, world_layers, dz - self.dzb if split else dz)

    def zb(self, z):
        return z[..., :self.dzb] if (z is not None and self.split) else z

    def zw(self, z):
        return z[..., self.dzb:] if (z is not None and self.split) else z

    def step(self, s, a, z):
        """One imagined step: (K, B, NS) states, (K, B, 9) fingertip targets, (1|K, B, dz) felt context -> next states."""
        mb, _ = self.body(body_features(s, a), self.zb(z))
        db = mb * self.body.sd_out + self.body.mu_out
        dtip = db[..., 18:27]
        mw, _ = self.world(world_features(s, a, dtip), self.zw(z))
        c, q, v, w = world_decode(s, mw * self.world.sd_out + self.world.mu_out)
        return torch.cat([s[..., D_JP] + db[..., 0:9], db[..., 9:18], s[..., D_TIP] + dtip, c, q, v, w,
                          s[..., D_SIZE]], -1)

    def nll(self, s, a, s2, z, reduce=True):
        """Gaussian negative log-likelihood of observed transitions (inputs (K|1, B, ...))."""
        yb = (body_targets(s, s2) - self.body.mu_out) / self.body.sd_out
        yw = (world_targets(s, s2) - self.world.mu_out) / self.world.sd_out
        if s.shape[0] != self.k:
            s, a, s2 = (x.expand(self.k, -1, -1) for x in (s, a, s2)); yb, yw = yb.expand(self.k, -1, -1), yw.expand(self.k, -1, -1)
        mb, lb = self.body(body_features(s, a), self.zb(z))
        mw, lw = self.world(world_features(s, a, s2[..., D_TIP] - s[..., D_TIP]), self.zw(z))
        nb = ((mb - yb) ** 2) * torch.exp(-lb) + lb
        nw = ((mw - yw) ** 2) * torch.exp(-lw) + lw
        if reduce:
            return nb.mean() + nw.mean()
        return nb, nw, (mb, lb, yb), (mw, lw, yw)


def load_model(path, dev):
    """A saved body-and-world model, built to the sizes stored with it."""
    ck = torch.load(path, map_location=dev)
    m = BodyWorld(dz=ck.get("dz", DZ), split=bool(ck.get("split", False)), world_h=ck.get("world_h", 512),
                  world_layers=ck.get("world_layers", 4)).to(dev)
    m.load_state_dict(ck["model"]); return m


def _T(x, dev):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)


def fit_normalizers(m, S, A, S2, dev):
    s, a, s2 = _T(S, dev), _T(A, dev), _T(S2, dev)
    with torch.no_grad():
        for ens, f, y in ((m.body, body_features(s, a), body_targets(s, s2)),
                          (m.world, world_features(s, a, s2[:, D_TIP] - s[:, D_TIP]), world_targets(s, s2))):
            ens.mu_in.copy_(f.mean(0)); ens.sd_in.copy_(f.std(0).clamp_min(1e-3))
            ens.mu_out.copy_(y.mean(0)); ens.sd_out.copy_(y.std(0).clamp_min(1e-4))


GROUPS = {"joints": ("b", slice(0, 18)), "tips": ("b", slice(18, 27)), "cube pos": ("w", slice(0, 3)),
          "cube rot": ("w", slice(3, 6)), "cube vel": ("w", slice(6, 12))}


def _robust_sq(x, c=10.0):
    """x^2 up to |x| = c, then linear (a Huber loss scaled to x^2): an outlier (a cube thrown out of the arena, OBS
    5.113) cannot dominate learning, while ordinary errors are untouched."""
    ax = x.abs()
    return torch.where(ax < c, x * x, 2 * c * ax - c * c)


def unroll_loss(m, s, a, s2, ep, Z, starts, k):
    """Imagination's own error: roll the model forward k steps from real states with the real commands and compare
    with what happened (fingertips and cube; physical units: 1 cm, 5 mm, rotation 1 - <q, q_true>^2). Robust beyond
    10 units (10 cm of fingertip, 5 cm of cube error)."""
    st = s[starts]; zz = Z[ep[starts]] if m.dz else None; loss = 0.0
    for j in range(k):
        st = m.step(st, a[starts + j], zz); tj = s2[starts + j]
        loss = loss + _robust_sq((st[..., D_TIP] - tj[..., D_TIP]) / 0.01).mean() \
            + _robust_sq((st[..., D_CPOS] - tj[..., D_CPOS]) / 0.005).mean() \
            + ((1 - (st[..., D_CQ] * tj[..., D_CQ]).sum(-1) ** 2) / 0.005).mean()
    return loss / k


def train(m, Z, D, dev, epochs=20, batch=1024, lr=1e-3, lr_z=3e-3, lam_z=1e-2, val=0.05, log=print, fresh=False, seed=0,
          salience=0.0, unroll=0, w_unroll=0.05, graph=None):
    """Fit body, world and the per-episode felt contexts Z (n_episodes, dz) on all experience D = {S, A, S2, EP}.
    salience > 0: emotional salience in consolidation (IDEA.md: emotion gates how strongly experience is written):
    each experience is replayed in proportion to (its surprise under the current model) ** salience, so rare events
    (a cube that tips, a first lift) are not drowned by the common ones.
    unroll > 0: also train on the model's own k-step rollouts (imagination's compounding error), weight w_unroll.
    graph (default: on CUDA, unless MU_GRAPH=0): every training step is replayed as one recorded CUDA graph. The math is
    the same; Python no longer launches some 3,000 small kernels per step, which on a slow host CPU made training 4x
    slower than the GPU allows (OBS 5.110). Each epoch's last partial batch is dropped.
    Returns validation MSE per group with the felt context and without it (z = 0): what feeling explains."""
    if graph is None:
        graph = dev.type == "cuda" and os.environ.get("MU_GRAPH", "1") != "0"
    rng = np.random.default_rng(seed)
    S, A, S2, EP = D["S"], D["A"], D["S2"], D["EP"]
    n = len(S); perm0 = rng.permutation(n); nv = max(int(n * val), 1); vi, ti = perm0[:nv], perm0[nv:]
    if fresh:
        fit_normalizers(m, S[ti], A[ti], S2[ti], dev)
    s, a, s2 = _T(S, dev), _T(A, dev), _T(S2, dev); ep = torch.as_tensor(EP, device=dev, dtype=torch.long)
    groups = [{"params": m.parameters(), "lr": lr, "weight_decay": 1e-5}]
    if m.dz:
        groups.append({"params": [Z], "lr": lr_z, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, capturable=graph)
    pw = None
    if salience > 0 and not fresh:                                       # surprise of every experience, current model
        with torch.no_grad():
            sur = torch.empty(len(ti), device=dev)
            for i in range(0, len(ti), 65536):
                j = torch.as_tensor(ti[i:i + 65536], device=dev)
                nb, nw, _, _ = m.nll(s[j][None], a[j][None], s2[j][None], Z[ep[j]][None] if m.dz else None, reduce=False)
                sur[i:i + len(j)] = nb.mean((0, 2)) + nw.mean((0, 2))
            sur = sur - sur.min() + 1e-3
            pw = (sur ** salience).cpu().numpy().astype(np.float64); pw /= pw.sum()
    boot = [rng.choice(ti, len(ti), p=pw) for _ in range(m.k)]
    if unroll:                                                           # starts whose next k steps are one episode
        EPa = np.asarray(EP); okst = np.nonzero(EPa[:-(unroll - 1) or None] == EPa[unroll - 1:])[0] if unroll > 1 else np.arange(n)
        okst = np.setdiff1d(okst, vi)

    def loss_of(bi, st0):
        z = Z[ep[bi]] if m.dz else None
        loss = m.nll(s[bi], a[bi], s2[bi], z) + 0.01 * (m.body.max_lv.sum() - m.body.min_lv.sum()
                                                        + m.world.max_lv.sum() - m.world.min_lv.sum())
        if m.dz:
            loss = loss + lam_z * (z ** 2).mean()
        if unroll:
            loss = loss + w_unroll * unroll_loss(m, s, a, s2, ep, Z, st0, unroll)
        return loss

    if graph:                                       # fixed buffers the recorded step reads its batch from
        bi_buf = torch.zeros((m.k, batch), dtype=torch.long, device=dev)
        st_buf = torch.zeros((m.k, batch // 4), dtype=torch.long, device=dev) if unroll else None
        side, g, warm = torch.cuda.Stream(), None, 0
    for _ in range(epochs):
        perm = [rng.permutation(b) for b in boot]
        if not graph:
            for i in range(0, len(ti), batch):
                bi = torch.as_tensor(np.stack([p[i:i + batch] for p in perm]), device=dev)
                if bi.shape[1] == 0:
                    break
                st0 = torch.as_tensor(rng.choice(okst, (m.k, batch // 4)), device=dev) if unroll else None
                loss = loss_of(bi, st0)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            continue
        nb = len(ti) // batch                       # the whole epoch's batches go to the GPU at once: no host sync
        P = torch.as_tensor(np.stack([p[:nb * batch] for p in perm]), device=dev)
        ST = torch.as_tensor(rng.choice(okst, (nb, m.k, batch // 4)), device=dev) if unroll else None
        for j in range(nb):
            bi_buf.copy_(P[:, j * batch:(j + 1) * batch])
            if unroll:
                st_buf.copy_(ST[j])
            if g is None and warm < 3:              # the first steps run normally, on a side stream, then one is recorded
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    opt.zero_grad(set_to_none=True); loss_of(bi_buf, st_buf).backward(); opt.step()
                torch.cuda.current_stream().wait_stream(side); warm += 1
                continue
            if g is None:
                g = torch.cuda.CUDAGraph(); opt.zero_grad(set_to_none=True)
                with no_gc(), torch.cuda.graph(g):
                    loss_of(bi_buf, st_buf).backward(); opt.step()
            g.replay()
    if graph:
        torch.cuda.synchronize(); opt.zero_grad(set_to_none=True); del g
    out = {}
    with torch.no_grad():
        vt = torch.as_tensor(vi, device=dev)
        for tag, zz in (("felt", Z[ep[vt]][None] if m.dz else None),
                        ("unfelt", torch.zeros(1, len(vi), m.dz, device=dev) if m.dz else None)):
            _, _, (mb, _, yb), (mw, _, yw) = m.nll(s[vt][None], a[vt][None], s2[vt][None], zz, reduce=False)
            eb = ((mb.mean(0) - yb[0]) ** 2).mean(0); ew = ((mw.mean(0) - yw[0]) ** 2).mean(0)
            for g, (part, sl) in GROUPS.items():
                out[f"{g} ({tag})"] = float((eb if part == "b" else ew)[sl].mean())
            if not m.dz:
                break
    log("model fit, normalized val MSE: " + ", ".join(f"{k} {v:.3f}" for k, v in out.items()))
    return out


# ------------------------------------------------------------------ feel: the felt context, inferred while acting
class Feel:
    """For every robot: its felt context z, inferred from this episode's transitions by prediction error (a few Adam
    steps per control step, per-robot learning rate = the emotion's plasticity)."""

    def __init__(self, m, E, dev, T=48, lr=0.05, steps=3, lam=1e-2):
        self.m, self.E, self.dev, self.T, self.lr, self.steps, self.lam = m, E, dev, T, lr, steps, lam
        self.reset()

    def reset(self):
        E, T, dev = self.E, self.T, self.dev
        self.z = torch.zeros(E, self.m.dz, device=dev)
        self.m1 = torch.zeros_like(self.z); self.m2 = torch.zeros_like(self.z); self.k = 0
        self.bs = torch.zeros(E, T, NS, device=dev); self.ba = torch.zeros(E, T, 9, device=dev)
        self.bs2 = torch.zeros(E, T, NS, device=dev); self.n = 0

    def observe(self, s, a, s2):
        i = self.n % self.T
        self.bs[:, i], self.ba[:, i], self.bs2[:, i] = s, a, s2; self.n += 1

    def update(self, gain):
        if not self.m.dz or self.n == 0:
            return
        L = min(self.n, self.T); E = self.E
        s = self.bs[:, :L].reshape(1, E * L, NS); a = self.ba[:, :L].reshape(1, E * L, 9)
        s2 = self.bs2[:, :L].reshape(1, E * L, NS)
        lr = (self.lr * gain)[:, None]
        for _ in range(self.steps):
            z = self.z.clone().requires_grad_(True)
            zz = z.repeat_interleave(L, 0)[None]
            nb, nw, _, _ = self.m.nll(s, a, s2, zz, reduce=False)
            per = (nb.mean(-1) + nw.mean(-1)).mean(0).reshape(E, L).mean(1)
            loss = per.sum() + self.lam * (z ** 2).sum()
            g, = torch.autograd.grad(loss, z)
            self.k += 1
            self.m1 = 0.9 * self.m1 + 0.1 * g; self.m2 = 0.999 * self.m2 + 0.001 * g * g
            mh = self.m1 / (1 - 0.9 ** self.k); vh = self.m2 / (1 - 0.999 ** self.k)
            self.z = (self.z - lr * mh / (vh.sqrt() + 1e-6)).detach()


# ------------------------------------------------------------------ grasping
_FACE_SETS = [(0, 2, 1), (0, 2, 3), (1, 3, 0), (1, 3, 2)]       # an opposing pair of side faces + one more
_PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


def face_grasp(s, depth):
    """An opposing grasp (OBS 5.103): the three fingertips at the centres of three side faces of the cube (an opposite
    pair and one more), at mid-height, `depth` m past the surface (negative: just off it). Of the 4 face sets x 6
    finger orders, the one with the least fingertip travel. s (n, NS) -> fingertip targets (n, 3, 3)."""
    c, q = s[:, D_CPOS], s[:, D_CQ]
    yaw = canon_yaw(q); h = s[:, D_SIZE][:, 0] / 2
    ang = yaw[:, None] + torch.arange(4, device=s.device)[None] * (math.pi / 2)            # the 4 side-face normals
    r = (h - (depth if torch.is_tensor(depth) else torch.full_like(h, depth)))[:, None]
    faces = torch.stack([c[:, None, 0] + r * torch.cos(ang), c[:, None, 1] + r * torch.sin(ang),
                         c[:, None, 2].expand(-1, 4)], -1)                                  # (n, 4, 3)
    tips = s[:, D_TIP].reshape(-1, 3, 3)
    best, best_cost = None, None
    for fs in _FACE_SETS:
        for pm in _PERMS:
            cand = faces[:, [fs[pm[0]], fs[pm[1]], fs[pm[2]]]]
            cost = (cand - tips).norm(dim=-1).sum(-1)
            if best is None:
                best, best_cost = cand.clone(), cost
            else:
                better = cost < best_cost
                best[better], best_cost = cand[better], torch.minimum(cost, best_cost)
    return best


# ------------------------------------------------------------------ imagination
def colored_noise(shape, beta, dev):
    """Unit-variance Gaussian noise whose power spectrum along the last axis goes as 1/f^beta (iCEM, Pinneri et al.
    2020; the construction of the `colorednoise` package). beta 0 is white noise; at 2-3 a sampled plan holds a steady
    intention (keep gripping, keep rising) with the moves varying around it (OBS 5.112). Normalized by the exact
    variance (the package's normalization leaves out the constant term, which dominates at short horizons)."""
    n = shape[-1]
    f = torch.fft.rfftfreq(n, device=dev).clamp_min(1.0 / n)
    sc = f ** (-beta / 2)
    sr = torch.randn(*shape[:-1], len(f), device=dev) * sc
    si = torch.randn(*shape[:-1], len(f), device=dev) * sc
    si[..., 0] = 0; sr[..., 0] = sr[..., 0] * math.sqrt(2)
    edge = n % 2 == 0 and n > 1                               # the Nyquist term is real
    if edge:
        si[..., -1] = 0; sr[..., -1] = sr[..., -1] * math.sqrt(2)
    var = 2 * sc[0] ** 2 + 4 * (sc[1:len(f) - edge] ** 2).sum() + (2 * sc[-1] ** 2 if edge else 0.0)
    return torch.fft.irfft(torch.complex(sr, si), n=n) * n / torch.sqrt(var)   # exactly unit variance per step


SYN_STD =[0.6 * STEP_MAX] * 3 + [0.4, 0.006] + [0.3 * STEP_MAX] * 9
SYN_LIM = [STEP_MAX] * 3 + [0.8, 0.012] + [STEP_MAX] * 9


def synergy_moves(s, p, grip=False, smax=STEP_MAX):
    """Motor synergies (the fingers move as a hand): plan variables p (..., 14) -> fingertip moves (..., 9) for states s.
    A shared translation (3), a twist about the cube's vertical axis (1, rad), a squeeze toward the cube's axis (1, m)
    and each fingertip's own correction (9).
    grip=True: the fifth synergy is a grip set-point instead of a squeeze (OBS 5.101): how far past the cube's surface
    the fingertips aim (m; 0 or less = no grip). A steady setting keeps a steady force, so holding and lifting is two
    constant numbers (grip, rise), as in a human grip. Position commands are relative to where the fingertips are, so a
    squeeze must be re-issued every step or the grip lets go.
    grip="face" (OBS 5.143): each fingertip aims at the centre of its nearest side face, the set-point deep along that
    face's normal. The radial squeeze (toward the cube's axis) is normal to a face only at the face's centre; off it, it
    pushes the fingertip toward a corner."""
    rel = s[..., D_TIP].unflatten(-1, (3, 3)) - s[..., D_CPOS].unsqueeze(-2)
    flat = torch.cat([rel[..., :2], torch.zeros_like(rel[..., 2:])], -1)
    u = flat / flat.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    twist = torch.stack([-rel[..., 1], rel[..., 0], torch.zeros_like(rel[..., 0])], -1) * p[..., 3:4].unsqueeze(-2)
    if grip:
        d = p[..., 4:5].unsqueeze(-2); h = (s[..., D_SIZE][..., :1] / 2).unsqueeze(-2)
        on = (d / 0.004).clamp(0.0, 1.0)                           # a grip fades in over its first 4 mm
        if grip == "face":                                          # along the nearest face's normal, centred on it
            yaw = canon_yaw(s[..., D_CQ])[..., None, None]
            ax = torch.cat([torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)], -1)
            ay = torch.cat([-torch.sin(yaw), torch.cos(yaw), torch.zeros_like(yaw)], -1)
            px, py = (flat * ax).sum(-1, keepdim=True), (flat * ay).sum(-1, keepdim=True)
            n = torch.where(px.abs() >= py.abs(), torch.sign(px) * ax, torch.sign(py) * ay)
            squeeze = on * (n * (h - d) - flat)
        else:
            squeeze = on * (u * (h - d) - flat)                     # toward the set-point inside the side faces
    else:
        squeeze = -u * p[..., 4:5].unsqueeze(-2)
    mv = p[..., None, 0:3] + twist + squeeze + p[..., 5:14].unflatten(-1, (3, 3))
    return mv.flatten(-2).clamp(-smax, smax)


class Imagine:
    """CEM-MPC over fingertip-target moves for E robots at once, rolled out through the K body-and-world models."""

    def __init__(self, m, dev, H=12, N=500, iters=4, elite=50, w_tip=1.0, w_goal=3.0, w_rot=0.2, w_move=0.02,
                 w_cur=1.0, amp=True, compile=None, synergy=False, tip_near=0.0, fine_near=0.0, fine_min=0.25,
                 rot_near=0.0, w_rot_near=1.0, k_plan=0, beta=0.0, step_max=STEP_MAX, finger_scale=1.0):
        self.m, self.dev, self.H, self.N, self.iters, self.elite = m, dev, H, N, iters, elite
        self.beta = beta            # > 0: plans sampled with colored noise (1/f^beta over the horizon): steady
                                    # intentions, such as a grip held while rising (OBS 5.112; iCEM)
        self.synergy = bool(synergy); self.grip = "face" if synergy == "grip_face" else synergy == "grip"
        self.D = 14 if synergy else 9
        self.caution_mode = "motion"   # "motion": caution about how uncertain the cube's motion is (OBS 5.85; it makes an
                                       # aroused MU shy of touching the cube); "outcome": about how uncertain the result is
        self.tip_near = tip_near    # > 0: the pull of the fingertips to the cube fades as the cube nears its goal (m):
                                    # once the cube is in place, nothing makes MU keep pressing on it
        self.fine_near, self.fine_min = fine_near, fine_min   # > 0: coarse to fine; within fine_near (m) of the goal the
                                    # imagined moves shrink (down to fine_min of their usual spread): careful finishing
        self.rot_near, self.w_rot_near = rot_near, w_rot_near   # > 0: within rot_near (m) of the goal the cube's turn
                                    # weighs up to w_rot_near (OBS 5.108: placed cubes stayed 12.7 deg off)
        self.k_plan = k_plan        # > 0: imagine with only this many of the ensemble's members (cheaper planning)
        self.smax = step_max        # the largest fingertip command per step (m). Under position control the command
                                    # offset is the force: CausalWorld's grasp program lifts with a median 3.6 cm rise
                                    # command, above the default 2 cm (OBS 5.112)
        k = step_max / STEP_MAX
        std, lim = list(SYN_STD), list(SYN_LIM)
        for i in list(range(0, 3)) + list(range(5, 14)):            # translations and per-finger moves scale with it
            std[i], lim[i] = std[i] * k, lim[i] * k
        for i in range(5, 14):                  # finger_scale < 1: a hand that holds still, the fingers moving together
            std[i], lim[i] = std[i] * finger_scale, lim[i] * finger_scale   # (OBS 5.113: per-finger noise in a hold)
        if self.grip:                                               # grip set-point: -1 cm (free) .. +1.5 cm (firm)
            std[4], lim[4] = 0.006, 0.015
        self.std0 = torch.as_tensor(std if synergy else [step_max * 0.6] * 9, device=dev)
        self.lim = torch.as_tensor(lim if synergy else [step_max] * 9, device=dev)
        self.stepf = m.step if not compile else torch.compile(m.step, dynamic=False, mode=compile)
        self.w = dict(tip=w_tip, goal=w_goal, rot=w_rot, move=w_move, cur=w_cur)
        self.lo, self.hi = torch.as_tensor(LOW, device=dev), torch.as_tensor(HIGH, device=dev)
        self.sym = torch.as_tensor(SYM, device=dev)
        self.amp = amp and dev.type == "cuda"
        self.mean = None
        self.graph = dev.type == "cuda" and os.environ.get("MU_GRAPH", "1") != "0"   # imagination as recorded CUDA
        self.graphs = {}            # graphs, one per kind of call (OBS 5.110): the same rollouts, without Python launching
                                    # every small kernel of every imagined step

    def reset(self, idx=None):
        if self.mean is not None:
            if idx is None:
                self.mean.zero_()
            else:
                self.mean[idx] = 0

    def goal_cost(self, S, gp, gq):
        cube, h = S[..., D_CPOS], S[..., D_SIZE][..., 0] / 2
        tips = S[..., D_TIP].unflatten(-1, (3, 3))
        c_tip = (tips - cube.unsqueeze(-2)).norm(dim=-1).mean(-1)
        c_goal = (cube - gp).norm(dim=-1)
        c_rot = sym_angle(S[..., D_CQ], gq, self.sym)
        w_tip = self.w["tip"] * ((c_goal / self.tip_near).clamp(max=1.0) if self.tip_near > 0 else 1.0)
        w_rot = self.w["rot"]
        if self.rot_near > 0:
            w_rot = w_rot + (self.w_rot_near - w_rot) * (1 - (c_goal / self.rot_near).clamp(max=1.0))
        return w_tip * c_tip + self.w["goal"] * c_goal + w_rot * c_rot, c_goal + 0.02 * c_rot, h

    @torch.no_grad()
    def plan(self, s0, gp, gq, z, risk=None, aim=None, jumping=None, play=False):
        """s0 (E, NS) states; gp, gq (E, 3/4) goal; z (E, dz) felt context; risk (E,) caution; aim (E, 3, 3) fingertip
        aims for robots in a jump (jumping (E,) bool); play: curiosity instead of a goal.
        Returns fingertip targets (E, 9) and the imagined final goal error of the chosen plan (E,)."""
        dev, H, N, K = self.dev, self.H, self.N, self.m.k
        E = len(s0)
        D = self.D
        if self.mean is None or self.mean.shape[0] != E:
            self.mean = torch.zeros(E, H, D, device=dev)
        else:
            self.mean = torch.cat([self.mean[:, 1:], torch.zeros(E, 1, D, device=dev)], 1)
        std = self.std0.expand(E, H, D).clone()
        if self.fine_near > 0 and not play:
            err0 = (s0[:, D_CPOS] - gp).norm(dim=-1) + 0.02 * sym_angle(s0[:, D_CQ], gq, self.sym)
            std = std * (err0 / self.fine_near).clamp(self.fine_min, 1.0)[:, None, None]
        best, best_err = None, None
        for _ in range(self.iters):
            eps = (colored_noise((E, N, D, H), self.beta, dev).transpose(-1, -2) if self.beta > 0
                   else torch.randn(E, N, H, D, device=dev))
            moves = self.mean.unsqueeze(1) + std.unsqueeze(1) * eps
            moves = torch.maximum(torch.minimum(moves, self.lim), -self.lim)
            moves[:, 0] = self.mean
            cost, err = self._rollout(s0, moves, gp, gq, z, risk, aim, jumping, play)
            el = cost.topk(self.elite, dim=1, largest=False).indices
            em = torch.gather(moves, 1, el[:, :, None, None].expand(-1, -1, H, D))
            self.mean = 0.2 * self.mean + 0.8 * em.mean(1); std = 0.2 * std + 0.8 * em.std(1)
            best = em[:, 0]; best_err = torch.gather(err, 1, el[:, :1])[:, 0]
        self.last_best = best                                   # the chosen plan (E, H, D), for diagnostics
        first = synergy_moves(s0, best[:, 0], self.grip, self.smax) if self.synergy else best[:, 0]
        target = (s0[:, D_TIP] + first).clamp(self.lo, self.hi)
        return target, best_err

    def _rollout(self, s0, moves, gp, gq, z, risk, aim, jumping, play):
        """rollout(), replayed from a recorded CUDA graph when on the GPU. The outputs are the graph's own tensors,
        overwritten by the next call: use them before imagining again. The graph is recorded at the first call of each
        kind, with the settings of that moment (cost weights `self.w`, `tip_near`, ...): set them before imagining."""
        if not self.graph:
            return self.rollout(s0, moves, gp, gq, z, risk, aim, jumping, play)
        args = (s0, moves, gp, gq, z, risk, aim, jumping)
        key = (tuple(moves.shape), play) + tuple(x is None for x in args)
        if key not in self.graphs:
            bufs = [None if x is None else x.clone() for x in args]
            side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):                        # warm up (compiles stepf) off the capture
                for _ in range(2):
                    self.rollout(*bufs, play)
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with no_gc(), torch.cuda.graph(g):
                out = self.rollout(*bufs, play)
            self.graphs[key] = (g, bufs, out)
        g, bufs, out = self.graphs[key]
        for b, x in zip(bufs, args):
            if b is not None:
                b.copy_(x)
        g.replay()
        return out

    def rollout(self, s0, moves, gp, gq, z, risk, aim, jumping, play):
        E, N, H, _ = moves.shape; K = self.k_plan or self.m.k; B = E * N
        s = s0[:, None].expand(E, N, NS).reshape(1, B, NS).expand(K, -1, -1).contiguous()
        rep = lambda x: x[:, None].expand(E, N, *x.shape[1:]).reshape(1, B, *x.shape[1:])
        g_p, g_q = rep(gp), rep(gq)
        zz = rep(z) if self.m.dz else None
        mv = moves.reshape(B, H, moves.shape[-1])
        total = torch.zeros(K, B, device=s0.device); move_pen = 0.0
        cur = torch.zeros(B, device=s0.device)
        jump = rep(jumping.float())[0] if jumping is not None else None
        aims = rep(aim) if aim is not None else None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp, cache_enabled=not self.graph):
            for t in range(H):
                mv_t = synergy_moves(s, mv[None, :, t], self.grip, self.smax) if self.synergy else mv[None, :, t]
                move_pen = move_pen + (mv_t ** 2).sum(-1)
                tgt = (s[..., D_TIP] + mv_t).clamp(self.lo, self.hi)
                s = self.stepf(s, tgt, zz)
                c, err, h = self.goal_cost(s, g_p, g_q)
                if play:                                                       # curiosity: where the models disagree
                    spread = s[..., D_CPOS].std(0).sum(-1) / h.mean(0) + 0.3 * s[..., D_CQ].std(0).sum(-1)
                    near = (s[..., D_TIP].unflatten(-1, (3, 3)) - s[..., D_CPOS].unsqueeze(-2)).norm(dim=-1).mean(-1)
                    c = 0.05 * near / h - self.w["cur"] * spread[None]
                elif jump is not None:
                    tips = s[..., D_TIP].unflatten(-1, (3, 3))
                    c_aim = (tips - aims).norm(dim=-1).mean(-1)          # on the way, do not knock the cube off course
                    c = torch.where(jump[None] > 0, c_aim + self.w["goal"] * err, c)
                total = total + c * (1.0 if t < H - 1 else 3.0)
                if risk is not None and not play:
                    cur = cur + s[..., D_CPOS].std(0).sum(-1)
        total = total.mean(0) + self.w["move"] * move_pen.mean(0) / STEP_MAX ** 2
        if risk is not None and not play:
            if self.caution_mode == "outcome":                  # risk = not knowing whether it ends well: the spread,
                cur = err.std(0) * self.w["goal"] * 3.0          # across imagined futures, of the final goal error
            total = total + rep(risk[:, None])[0, :, 0] * cur
        return total.reshape(E, N), err.mean(0).reshape(E, N)


# ------------------------------------------------------------------ the mind: feel + emotion + imagination
class Mind:
    """One MU for E robots. feel: infer the felt context; emotion: surprise -> arousal -> plasticity and caution,
    frustration -> the jump."""

    def __init__(self, m, dev, E, feel=True, emotion=True, H=12, N=500, iters=4, elite=50, caution=1.0,
                 jump_after=40, jump_len=10, seed=0, compile=None, stuck="promised", aim="ring", approach_first=False,
                 synergy=False, tip_near=0.0, fine_near=0.0, fine_min=0.25, caution_mode="motion", insight=0.0,
                 feel_lr=0.05, feel_steps=3, feel_lam=1e-2, feel_gain=3.0, rot_near=0.0, w_rot_near=1.0, k_plan=0,
                 beta=0.0, step_max=STEP_MAX, finger_scale=1.0):
        self.m, self.dev, self.E, self.feel_on, self.emo_on = m, dev, E, feel and m.dz > 0, emotion
        self.imag = Imagine(m, dev, H=H, N=N, iters=iters, elite=elite, compile=compile, synergy=synergy, tip_near=tip_near,
                            fine_near=fine_near, fine_min=fine_min, rot_near=rot_near, w_rot_near=w_rot_near, k_plan=k_plan,
                            beta=beta, step_max=step_max, finger_scale=finger_scale)
        self.imag.caution_mode = caution_mode
        self.insight = insight      # > 0 (m): a frustrated MU imagines other approaches but jumps only if one is imagined
                                    # to end at least this much nearer the goal than its current plan (Hofstadter's jump)
        self.feel = Feel(m, E, dev, lr=feel_lr, steps=feel_steps, lam=feel_lam)
        self.feel_gain = feel_gain          # how much arousal speeds feeling (plasticity): rate x (1 + gain x arousal)
        self.caution, self.jump_after, self.jump_len = caution, jump_after, jump_len
        self.stuck = stuck          # "promised": frustrated only when imagination promised progress the world did not
                                    # give; "any": also when no imagined plan leads anywhere (stuck either way)
        self.wall_r = 0.14          # aim="adaptive": a cube farther out than this (m) is against the wall: grasp it
        self.aim_mode = aim         # where the jump goes: "ring" (three new sides at random) or "imagined"
                                    # (counterfactual imagination: the approach whose imagined push works best)
        self.approach_first = approach_first   # imagine the approach before the first move of an episode
        self.g = torch.Generator(device="cpu").manual_seed(seed)
        self.reset()

    def reset(self):
        E, dev = self.E, self.dev
        self.feel.reset(); self.imag.reset()
        self.arousal = torch.zeros(E, device=dev); self.frustration = torch.zeros(E, device=dev)
        self.best = torch.full((E,), 1e9, device=dev); self.expect = torch.zeros(E, device=dev)
        self.jump_t = torch.zeros(E, dtype=torch.long, device=dev); self.aim = torch.zeros(E, 3, 3, device=dev)
        self.log = {"surprise": [], "arousal": [], "jumps": 0}; self._approached = False

    def z(self):
        return self.feel.z if self.feel_on else torch.zeros(self.E, self.m.dz, device=self.dev)

    @torch.no_grad()
    def act(self, O, play=False, noise=0.0, rng=None):
        s0 = _T(dyn_state(O), self.dev)
        gp, gq = _T(O[:, GPOS], self.dev), _T(O[:, GQ], self.dev)
        risk = self.caution * self.arousal if self.emo_on else None
        aims = self.emo_on or self.approach_first                 # the jump (emotion) or the first approach (reasoning)
        jumping = (self.jump_t > 0) if aims else None
        tgt, err = self.imag.plan(s0, gp, gq, self.z(), risk, self.aim if aims else None, jumping, play)
        self.expect = err
        a = tgt.cpu().numpy()
        if noise > 0:
            a = np.clip(a + rng.normal(0, noise, a.shape), LOW, HIGH)
        return a.astype(np.float32)

    def observe(self, O, A, O2):
        s, a, s2 = _T(dyn_state(O), self.dev), _T(A, self.dev), _T(dyn_state(O2), self.dev)
        if self.emo_on or self.feel_on:
            with torch.no_grad():
                zz = self.z()[None]
                _, _, (mb, lb, yb), (mw, lw, yw) = self.m.nll(s[None], a[None], s2[None], zz, reduce=False)
                sur = []
                for mu, lv, y in ((mb, lb, yb), (mw, lw, yw)):     # error beyond the model's own expected error
                    var = lv.exp().mean(0) + mu.var(0)
                    sur.append(torch.log((((mu.mean(0) - y[0]) ** 2) / var).mean(-1) + 1e-6))
                surprise = torch.maximum(*sur)
            self.arousal = 0.85 * self.arousal + 0.15 * surprise.clamp(0, 4)
            self.log["surprise"].append(float(surprise.mean())); self.log["arousal"].append(float(self.arousal.mean()))
        if self.feel_on:
            self.feel.observe(s, a, s2)
            self.feel.update(1 + self.feel_gain * self.arousal if self.emo_on else torch.ones(self.E, device=self.dev))
        if self.approach_first and not self._approached:          # deliberate: imagine the approach before acting
            self._approached = True
            self.jump(torch.arange(self.E, device=self.dev), s2, _T(O2[:, GPOS], self.dev)); self.log["jumps"] -= self.E
        elif not self.emo_on:
            self.jump_t = (self.jump_t - 1).clamp_min(0)
        if self.emo_on:
            self._frustration(s2, O2)

    def _frustration(self, s2, O2):
        gp, gq = _T(O2[:, GPOS], self.dev), _T(O2[:, GQ], self.dev)
        g = (s2[:, D_CPOS] - gp).norm(dim=-1) + 0.02 * sym_angle(s2[:, D_CQ], gq, self.imag.sym)
        improved = g < self.best - 0.002
        self.best = torch.where(improved, g, self.best)
        promised = self.expect < g - 0.005                      # imagination expects progress the world does not give
        if self.stuck == "any":
            promised = torch.ones_like(promised)
        stalled = (~improved) & promised & (g > 0.015) & (self.jump_t == 0)
        self.frustration = torch.where(stalled, self.frustration + 1.0 / self.jump_after,
                                       (self.frustration - 2.0 / self.jump_after).clamp_min(0))
        self.jump_t = (self.jump_t - 1).clamp_min(0)
        go = self.frustration >= 1
        if go.any():                                            # the jump: let go, approach anew from other sides
            self.jump(go.nonzero()[:, 0], s2, gp, check=True)

    def jump(self, idx, s2, gp, check=False):
        if self.aim_mode == "adaptive":                         # push where pushing can work; at the wall, grasp
            c = s2[idx, D_CPOS]; wall = c[:, :2].norm(dim=-1) > self.wall_r
            aim = self.imagine_aim(s2[idx], gp[idx], self.z()[idx])
            if wall.any():
                g = face_grasp(s2[idx][wall], -0.006); g[..., 2] = 0.012; aim[wall] = g
            self.aim[idx] = aim
        elif self.aim_mode == "imagined":
            aim, imagined_err = self.imagine_aim(s2[idx], gp[idx], self.z()[idx], with_err=True)
            if check and self.insight > 0:                       # only an approach clearly better than the current plan
                better = imagined_err < self.expect[idx] - self.insight
                self.frustration[idx[~better]] = 0.5             # nothing better in sight: keep going, a little calmer
                idx, aim = idx[better], aim[better]
                if len(idx) == 0:
                    return
            self.aim[idx] = aim
        elif self.aim_mode in ("grasp", "grasp_low"):
            self.aim[idx] = self.grasp_aim(s2[idx])
        else:
            h = s2[idx, D_SIZE][:, 0] / 2
            th0 = torch.rand(len(idx), generator=self.g).to(self.dev) * 2 * math.pi
            th = th0[:, None] + torch.arange(3, device=self.dev)[None] * 2 * math.pi / 3
            ring = torch.stack([torch.cos(th) * 1.9 * h[:, None], torch.sin(th) * 1.9 * h[:, None],
                                0.6 * h[:, None].expand(-1, 3)], -1)
            self.aim[idx] = s2[idx, D_CPOS].unsqueeze(1) + ring
        self.jump_t[idx] = self.jump_len; self.frustration[idx] = 0; self.best[idx] = 1e9
        self.imag.reset(idx); self.log["jumps"] += int(len(idx))

    @torch.no_grad()
    def grasp_aim(self, s, gap=0.006):
        if self.aim_mode == "grasp_low":                       # as CausalWorld's grasp program: low on the faces
            aim = face_grasp(s, -gap); aim[..., 2] = 0.012; return aim
        return face_grasp(s, -gap) if self.aim_mode == "grasp" else self._nearest_side(s, gap)

    @torch.no_grad()
    def _nearest_side(self, s, gap=0.006):
        """Where to hold the cube: each fingertip goes to the cube's side nearest to it, at mid-height, just off the
        surface. The three fingers come from three sides (their bases are 120 degrees apart), so this closes a
        three-finger grasp; imagination then finds the squeeze and the lift."""
        c, h = s[:, D_CPOS], s[:, D_SIZE][:, 0] / 2
        rel = s[:, D_TIP].reshape(-1, 3, 3) - c[:, None]
        flat = torch.cat([rel[..., :2], torch.zeros_like(rel[..., 2:])], -1)
        u = flat / flat.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        aim = c[:, None] + u * (h[:, None, None] + gap)
        return torch.cat([aim[..., :2], c[:, None, 2:].expand(-1, 3, 1)], -1)

    @torch.no_grad()
    def imagine_aim(self, s, gp, z, A=9, T=15, step=0.008, with_err=False):
        """Counterfactual imagination: "if my fingertips stood here, against the cube's far side, and pushed toward the
        goal, where would the cube go?" A approach angles around the side away from the goal; the fingertips side by
        side just off the cube, pushing through its centre for T steps in the world model (the fingers assumed to follow
        their commands). The aim = the fingertip spots of the approach whose imagined push ends nearest the goal, each
        spot given to the fingertip nearest to it."""
        m, dev = self.m, self.dev; n = len(s); K = m.k
        c, h = s[:, D_CPOS], s[:, D_SIZE][:, 0] / 2
        d = gp - c; d = torch.cat([d[:, :2], torch.zeros_like(d[:, 2:])], 1)
        u = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        back = torch.atan2(-u[:, 1], -u[:, 0])
        ang = back[:, None] + torch.linspace(-1.2, 1.2, A, device=dev)[None]                 # (n, A)
        th = ang[:, :, None] + torch.tensor([-0.55, 0.0, 0.55], device=dev)[None, None]      # (n, A, 3)
        r = h[:, None, None] + 0.011
        tips = torch.stack([c[:, None, None, 0] + r * torch.cos(th), c[:, None, None, 1] + r * torch.sin(th),
                            (c[:, None, None, 2] - 0.3 * h[:, None, None]).expand(n, A, 3)], -1)   # (n, A, 3, 3)
        push = -torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1) * step  # (n, A, 3)
        S = s[:, None].expand(n, A, NS).clone(); S[..., D_TIP] = tips.flatten(-2)
        S = S.reshape(1, n * A, NS).expand(K, -1, -1).contiguous()
        zz = z[:, None].expand(n, A, z.shape[-1]).reshape(1, n * A, -1) if m.dz else None
        mv = push[:, :, None, :].expand(n, A, 3, 3).reshape(1, n * A, 9).expand(K, -1, -1)
        for _ in range(T):
            mw, _ = m.world(world_features(S, S[..., D_TIP] + mv, mv), m.zw(zz))
            nc, nq, nv, nw = world_decode(S, mw * m.world.sd_out + m.world.mu_out)
            S = torch.cat([S[..., :D_TIP.start], S[..., D_TIP] + mv, nc, nq, nv, nw, S[..., D_SIZE]], -1)
        g = gp[:, None].expand(n, A, 3).reshape(1, n * A, 3)
        final = (S[..., D_CPOS] - g).norm(dim=-1).mean(0).reshape(n, A)
        spots = tips[torch.arange(n, device=dev), final.argmin(1)]                              # (n, 3, 3)
        now = s[:, D_TIP].reshape(n, 3, 3)                       # give each spot to the nearest fingertip (6 orders)
        perms = torch.tensor([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]], device=dev)
        cost = torch.stack([(spots[:, p] - now).norm(dim=-1).sum(-1) for p in perms], 1)
        best = perms[cost.argmin(1)]
        aim = torch.gather(spots, 1, best[:, :, None].expand(-1, -1, 3))
        return (aim, final.min(1).values) if with_err else aim
