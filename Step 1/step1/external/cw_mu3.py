"""MU v3 on CausalWorld (ADR-E52; OBS 5.88): imagination guided by one-shot felt memory and budgeted by emotion.

IDEA.md: "Memory is a neural memory over learned embeddings, written in one shot ... so recalling the nearest felt
experiences is analogy"; "Emotion acts as neuromodulation, gating how strongly experience is written and how boldly MU
acts"; bounded deliberation (an energy cost per imagined step). Emotion and memory work in parallel:

  MEMORY    every executed stretch of action is written once, with what it did: the situation as MU felt it (fingertips,
            goal and cube motion in the cube's own frame and size, plus the felt context of body and world), the
            fingertip moves (in that frame) and the progress they made toward the goal. Recall = the nearest felt
            situations whose moves made progress; their moves, carried into the present frame, are offered to
            imagination as candidate plans (analogy in action).
  EMOTION   decides how much to imagine. Calm, in a familiar situation, MU checks a few variations of what memory and its
            last plan suggest (64 imagined plans, one round). Surprised (arousal), frustrated, letting go (the jump),
            or in a situation unlike anything remembered, it imagines in full (500 plans, four rounds).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from step1.external import cw_mu2 as M2
from step1.external.cw_mu2 import (STEP_MAX, NS, D_TIP, D_CPOS, D_CQ, D_CV, D_SIZE, GPOS, GQ, _T, dyn_state, frame,
                                   rot, qmul, qz, yaw_of)

DK_BASE = 21                                     # situation features before the felt context


def situation(s, gp, gq, z):
    """How the situation feels, in the cube's frame and size: fingertips, goal, the goal's turn (folded to the cube's
    quarter-turn symmetry), cube motion and tilt, and the felt context."""
    c, q, yaw, co, si, h = frame(s)
    c3, s3 = co[..., None], -si[..., None]
    rel = rot(s[..., D_TIP].unflatten(-1, (3, 3)) - c.unsqueeze(-2), c3, s3).flatten(-2) / h
    g = rot(gp - c, co, -si) / h
    d = yaw_of(gq) - yaw_of(q)
    v = rot(s[..., D_CV], co, -si) / h
    qr = qmul(qz(-yaw), q); qr = torch.where(qr[..., 3:4] < 0, -qr, qr)
    return torch.cat([rel, g, torch.sin(4 * d)[..., None], torch.cos(4 * d)[..., None], v, qr, z], -1)


def to_frame(moves, s):
    """World-frame fingertip moves (..., T, 9) -> the cube frame of state s, in half-sizes."""
    c, q, yaw, co, si, h = frame(s)
    m = moves.unflatten(-1, (3, 3))
    return (rot(m, co[..., None, None], -si[..., None, None]) / h[..., None, None]).flatten(-2)


def from_frame(moves, s):
    """Cube-frame moves (E, k, T, 9) in half-sizes -> world-frame moves for the robots in states s (E, NS)."""
    c, q, yaw, co, si, h = frame(s)
    m = moves.unflatten(-1, (3, 3)) * h[:, None, None, None]
    return rot(m, co[:, None, None, None], si[:, None, None, None]).flatten(-2)


class PlanMemory:
    """One-shot episodic memory of (felt situation -> moves -> progress)."""

    def __init__(self, dev, dk, H=12, cap=200_000):
        self.dev, self.H, self.cap = dev, H, cap
        self.K = torch.zeros(cap, dk, device=dev); self.V = torch.zeros(cap, H, 9, device=dev)
        self.G = torch.full((cap,), -1e9, device=dev); self.n = 0; self.ptr = 0
        self.mu = torch.zeros(dk, device=dev); self.sd = torch.ones(dk, device=dev); self.d_med = None

    def write(self, keys, moves, gain):
        n = len(keys)
        if n == 0:
            return
        i = (self.ptr + torch.arange(n, device=self.dev)) % self.cap
        self.K[i], self.V[i], self.G[i] = keys, moves, gain
        self.ptr = int((self.ptr + n) % self.cap); self.n = min(self.n + n, self.cap)
        if self.n >= 256 and (self.n < 5000 or self.ptr % 4096 < n):          # refresh the feature scale now and then
            K = self.K[:self.n]; self.mu = K.mean(0); self.sd = K.std(0) + 1e-3

    def recall(self, keys, k=8, min_gain=0.05):
        """The k nearest felt situations whose moves made progress: (E, k, H, 9) moves, (E,) nearest distance."""
        good = self.G[:self.n] > min_gain
        if int(good.sum()) < k:
            return None, None
        idx_good = good.nonzero()[:, 0]
        Kg = (self.K[idx_good] - self.mu) / self.sd
        q = (keys - self.mu) / self.sd
        d = torch.cdist(q, Kg)                                                     # (E, n_good)
        dk, ik = d.topk(k, dim=1, largest=False)
        return self.V[idx_good[ik]], dk[:, 0]

    def state_dict(self):
        return {"K": self.K[:self.n].cpu(), "V": self.V[:self.n].cpu(), "G": self.G[:self.n].cpu()}

    def load(self, sd):
        n = len(sd["K"]); self.K[:n], self.V[:n], self.G[:n] = (x.to(self.dev) for x in (sd["K"], sd["V"], sd["G"]))
        self.n = n; self.ptr = n % self.cap; K = self.K[:n]; self.mu = K.mean(0); self.sd = K.std(0) + 1e-3


class Imagine3(M2.Imagine):
    """CEM over a subset of robots with its own budget, with remembered plans offered as candidates."""

    @torch.no_grad()
    def plan_sub(self, idx, s0, gp, gq, z, risk, aim, jumping, N, iters, elite, extra=None):
        """Plan variables are fingertip moves (9 per step), or synergies (14 per step) when self.synergy; a remembered
        plan enters as per-finger corrections with no shared motion. Returns the first fingertip move per robot."""
        H, D, n = self.H, self.D, len(idx)
        mean = self.mean[idx]
        std = self.std0.expand(n, H, D).clone()
        if self.fine_near > 0:
            err0 = (s0[idx, D_CPOS] - gp[idx]).norm(dim=-1) + 0.02 * M2.sym_angle(s0[idx, D_CQ], gq[idx], self.sym)
            std = std * (err0 / self.fine_near).clamp(self.fine_min, 1.0)[:, None, None]
        sub = lambda x: None if x is None else x[idx]
        best = best_err = None
        for it in range(iters):
            moves = mean.unsqueeze(1) + std.unsqueeze(1) * torch.randn(n, N, H, D, device=self.dev)
            moves = torch.maximum(torch.minimum(moves, self.lim), -self.lim)
            moves[:, 0] = mean
            if it == 0 and extra is not None:
                k = min(extra.shape[1], N - 1); ex = extra[:, :k].clamp(-STEP_MAX, STEP_MAX)
                if self.synergy:
                    ex = torch.cat([torch.zeros(*ex.shape[:-1], 5, device=self.dev), ex], -1)
                moves[:, 1:1 + k] = ex
            cost, err = self.rollout(s0[idx], moves, gp[idx], gq[idx], z[idx], sub(risk), sub(aim), sub(jumping), False)
            el = cost.topk(elite, dim=1, largest=False).indices
            em = torch.gather(moves, 1, el[:, :, None, None].expand(-1, -1, H, D))
            mean = 0.2 * mean + 0.8 * em.mean(1); std = 0.2 * std + 0.8 * em.std(1)
            best = em[:, 0]; best_err = torch.gather(err, 1, el[:, :1])[:, 0]
        self.mean[idx] = mean
        first = M2.synergy_moves(s0[idx], best[:, 0], self.grip) if self.synergy else best[:, 0]
        return first, best_err


class Mind3(M2.Mind):
    """MU v3: Mind (feel, emotion, the jump) + one-shot plan memory + an imagination budget set by emotion.
    memory: a PlanMemory (shared across robots and episodes) or None; write: keep writing what happens; budget: let
    emotion set how much to imagine (False = always imagine in full)."""

    def __init__(self, m, dev, E, memory=None, write=True, budget=True, N_low=64, iters_low=1, elite_low=8,
                 recall_k=16, arousal_hi=0.25, frustration_hi=0.3, far=1.5, emo_budget=True, **kw):
        compile_mode = kw.pop("compile", None)
        super().__init__(m, dev, E, **kw)
        old = self.imag
        self.imag = Imagine3(m, dev, H=old.H, N=old.N, iters=old.iters, elite=old.elite, compile=compile_mode and "default",
                             synergy=old.synergy, tip_near=old.tip_near, fine_near=old.fine_near, fine_min=old.fine_min)
        if compile_mode:                                         # robots are split into groups of varying size
            self.imag.stepf = torch.compile(m.step, dynamic=True)
        self.mem, self.write_on, self.budget_on = memory, write, budget
        self.N_low, self.iters_low, self.elite_low, self.recall_k = N_low, iters_low, elite_low, recall_k
        self.arousal_hi, self.frustration_hi, self.far, self.emo_budget = arousal_hi, frustration_hi, far, emo_budget
        self.evals = 0; self.decisions = 0; self.full = 0

    def reset(self):
        super().reset()
        H, E = self.imag.H, self.E
        self.hk = [None] * H; self.hs = [None] * H; self.hm = [None] * H; self.he = [None] * H; self.t = 0

    @torch.no_grad()
    def act(self, O, play=False, noise=0.0, rng=None):
        if play:
            return super().act(O, play=True, noise=noise, rng=rng)
        dev, E, H = self.dev, self.E, self.imag.H
        s0 = _T(dyn_state(O), dev); gp, gq = _T(O[:, GPOS], dev), _T(O[:, GQ], dev); z = self.z()
        key = situation(s0, gp, gq, z)
        im = self.imag
        if im.mean is None or im.mean.shape[0] != E:
            im.mean = torch.zeros(E, H, im.D, device=dev)
        else:
            im.mean = torch.cat([im.mean[:, 1:], torch.zeros(E, 1, im.D, device=dev)], 1)
        extra, near = (self.mem.recall(key, self.recall_k) if self.mem is not None and self.mem.n > 0 else (None, None))
        if extra is not None:
            extra = from_frame(extra, s0)
        risk = self.caution * self.arousal if self.emo_on else None
        jumping = (self.jump_t > 0) if self.emo_on else None
        aim = self.aim if self.emo_on else None
        full = torch.ones(E, dtype=torch.bool, device=dev)
        if self.budget_on and self.t >= 3 and extra is not None:
            if self.mem.d_med is None:
                self.mem.d_med = near.median()
            self.mem.d_med = 0.99 * self.mem.d_med + 0.01 * near.median()
            full = (near > self.far * self.mem.d_med)
            if self.emo_on and self.emo_budget:
                full = full | (self.arousal > self.arousal_hi) | (self.frustration > self.frustration_hi) | jumping
        first = torch.zeros(E, 9, device=dev); err = torch.zeros(E, device=dev)
        K = self.m.k
        for grp, N, iters, elite in ((full, im.N, im.iters, im.elite), (~full, self.N_low, self.iters_low, self.elite_low)):
            idx = grp.nonzero()[:, 0]
            if len(idx) == 0:
                continue
            f, e = im.plan_sub(idx, s0, gp, gq, z, risk, aim, jumping, N, iters, elite,
                               None if extra is None else extra[idx])
            first[idx], err[idx] = f, e
            self.evals += len(idx) * N * iters * H * K
        self.decisions += E; self.full += int(full.sum())
        self.expect = err
        tgt = (s0[:, D_TIP] + first).clamp(im.lo, im.hi)
        a = tgt.cpu().numpy()
        if noise > 0:
            a = np.clip(a + rng.normal(0, noise, a.shape), M2.LOW, M2.HIGH)
        self._pending = (key, s0)
        return a.astype(np.float32)

    def observe(self, O, A, O2):
        super().observe(O, A, O2)
        if self.mem is None or not self.write_on or not hasattr(self, "_pending"):
            return
        H = self.imag.H; dev = self.dev
        key, s0 = self._pending; del self._pending
        move = _T(A, dev) - s0[:, D_TIP]
        gp, gq = _T(O[:, GPOS], dev), _T(O[:, GQ], dev)
        err = (s0[:, D_CPOS] - gp).norm(dim=-1) + 0.02 * M2.sym_angle(s0[:, D_CQ], gq, self.imag.sym)
        i = self.t % H
        self.hk[i], self.hs[i], self.hm[i], self.he[i] = key, s0, move, err
        self.t += 1
        if self.t >= H:                                                    # the stretch that began H steps ago is done
            j = self.t % H                                                 # its start slot
            s2 = _T(dyn_state(O2), dev)
            err_now = (s2[:, D_CPOS] - _T(O2[:, GPOS], dev)).norm(dim=-1) + 0.02 * M2.sym_angle(s2[:, D_CQ], _T(O2[:, GQ], dev), self.imag.sym)
            order = [(j + k) % H for k in range(H)]
            moves = torch.stack([self.hm[k] for k in order], 1)            # (E, H, 9) world frame
            h0 = self.hs[j][:, D_SIZE][:, 0] / 2
            gain = (self.he[j] - err_now) / h0
            self.mem.write(self.hk[j], to_frame(moves, self.hs[j]), gain)

    def compute(self):
        """Imagined states per decision, and the share of decisions made with full imagination."""
        return self.evals / max(self.decisions, 1), self.full / max(self.decisions, 1)
