"""MU v4 on CausalWorld: emotion grown, not coded (ADR-E53; Step 1/math/17_emotion_on_the_robot.md).
MU is Dawit Chun's idea.

IDEA.md §0: emotions are not designed in; they emerge from (1) a body that can be lost, (2) a world that shifts, (3) a
parent through a narrow channel, (4) limited time to think. They run in parallel with memory (IDEA.md's foundation).

  BODY        energy (spent by effort and by thinking; food = the cube on its goal), wear per finger (pain as lost
              capacity: a worn finger is weaker), death. Lives inside MU; CausalWorld and its metric are untouched.
  AFFECT      a recurrent system with an 8-dim bottleneck z (2 fast, 6 slow: feelings into moods), trained ONLY to
              forecast the body's future (drive at 1/10/50/250 steps, wear onsets, death): emotion as allostasis.
              No reward, no policy gradient, no bootstrapped value (ADR-E52).
  MENTAL ACTS every 10 steps: how much to imagine, how bold or curious, how plastic, hold, call, let go. The knobs are
              designed (as neuromodulator systems are); when to turn them is learned, by forecasting what each act does
              to the body from MU's own record, with optimism that fades with age.
  MEMORY      one-shot records of what each touch did to the body, written as strongly as it was felt, grouped into felt
              kinds (change-point learning, math/14). It sets the grip before a lift, feeds emotion (anticipation), and
              emotion sets its doubt.
  PARENT      hears one bit (a call) and the child's age; feeds, soothes or guides its hand; care costs more as the child
              grows, so weaning is learned (math/10).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from step1.external import cw_mu2 as M
from step1.external.cw_mu import (TIP, CPOS, CSIZE, GPOS, GQ, LOW, HIGH, STEP_MAX, dyn_state, D_TIP, D_CPOS, D_CQ,
                                  D_SIZE, NS)

# ------------------------------------------------------------------ mental acts (the knobs; their use is learned)
THINK = [(100, 2, 10), (400, 4, 40), (1000, 6, 100)]          # plans, rounds, elite
RISK = [-1.0, 0.0, 1.0]                                        # curious, neutral, cautious
PLAST = [1.0, 5.0]                                             # felt-context learning: calm (x1), fast (x5)
FACTORS = [("think", 3), ("risk", 3), ("plast", 2), ("commit", 2), ("social", 2), ("jump", 2)]
NOPT = [n for _, n in FACTORS]
NM = sum(NOPT)
DEFAULT_ACTS = [1, 1, 0, 0, 0, 0]                              # MU v2.4: 400 x 4, neutral, calm, free, silent, stay
THINK_REF = 400 * 4 * 24 * 3                                   # imagined member-steps of the default, per real step
LIFE = 1500                                                    # steps a robot lives in learning (6 practice rounds x
                                                               # 250): every age scale is set from it (OBS 5.119)
HORIZONS = (1, 10, 50, 250)
NX = 1 + 3 + 3 + 3 + 1 + 2 + 1 + 1 + 4 + NM + 1 + 1 + 1        # affect inputs (see Mind4._affect_input)
X_UNSETTLED = 14                                               # the feeling that the plan is still settling
X_PRESENT = NX - 2                                             # someone is there to answer a call (the act values'
                                                               # context, OBS 5.142)


def acts_onehot(acts):
    """(E, 6) option indices -> (E, NM) one-hot."""
    out, o = np.zeros((len(acts), NM), np.float32), 0
    for j, n in enumerate(NOPT):
        out[np.arange(len(acts)), o + acts[:, j]] = 1; o += n
    return out


# ------------------------------------------------------------------ the body
@dataclass
class BodyParams:
    """Calibrated in S1 (math/17 §1: break-even at the default, starving in ~4 idle episodes, thinking ~ a push, ~0.1
    wear per hard-holding episode, 5-20% deaths). These are the starting values."""
    delta0: float = 0.001          # basal drain per step: an idle MU starves in ~4 episodes
    k_m: float = 0.001             # effort (per unit of normalized squared torque, summed over fingers)
    tau_ref: float = 0.36          # torque reference (N m), the actuators' scale
    k_t: float = 0.001             # thinking, per default amount of imagination
    k_f: float = 0.006             # food per step at full fractional success
    k_c: float = 0.03              # a call (one per decision). Fed half its hunger f(1-e) with chance p, a call pays
                                   # below e = 1 - k_c / (0.5 p): weaning moves the line (math/17 §4; OBS 5.121, 5.124)
    k_w: float = 0.0008            # wear per step per unit of excess contact force
    phi_comfort: float = 2.0       # N; set in S1 to the reflex's median grip force
    phi_ref: float = 2.0           # N
    k_i: float = 0.02              # wear per impact
    v_imp: float = 0.3             # m/s: a fingertip arriving faster than this into contact is an impact
    eta: float = 0.0005            # healing per step of an unloaded finger
    rest_heal: float = 0.05        # healing between episodes
    c_w: float = 0.5               # capacity loss: a fully worn finger moves half as far
    e_born: float = 0.8
    e_test: float = 0.7
    dt: float = 0.04               # s per control step (skip_frame 10 x 4 ms)
    contact_on: float = 0.2        # N


def drive(e, w):
    """Homeostatic drive D in [0, 1] (Keramati & Gutkin 2014; math/02): convex in the deficit."""
    return 0.5 * ((1 - e) ** 2 + (w ** 2).mean(-1))


class Body:
    """E bodies (numpy). A life runs across episodes; death (e = 0 or a finger fully worn) ends it, with drive 1 and no
    penalty term (math/02). Pain is lost capacity (math/01): `execute` weakens a worn finger's command."""

    def __init__(self, E, p: BodyParams | None = None, invulnerable=False):
        self.E, self.p, self.invulnerable = E, p or BodyParams(), invulnerable
        self.e = np.full(E, self.p.e_born, np.float32); self.w = np.zeros((E, 3), np.float32)
        self.age = np.zeros(E, np.float32); self.alive = np.ones(E, bool); self.prev_force = np.zeros((E, 3), np.float32)
        self.lives = 0; self.deaths = 0

    def D(self):
        return np.where(self.alive, drive(self.e, self.w), 1.0).astype(np.float32)

    def state(self):
        """(E, 4): energy and the three fingers' wear, for imagination."""
        return np.concatenate([self.e[:, None], self.w], 1).astype(np.float32)

    def execute(self, O, A):
        """The command each finger actually carries out: a worn finger falls short; a dead body holds still."""
        tips, a = O[:, TIP].reshape(-1, 3, 3), A.reshape(-1, 3, 3)
        k = (1 - self.p.c_w * self.w)[..., None]
        out = tips + k * (a - tips)
        out[~self.alive] = tips[~self.alive]
        return np.clip(out.reshape(-1, 9), LOW, HIGH).astype(np.float32)

    def effort(self, O, A, sense):
        """Per finger: squared applied torque (normalized), or the commanded offset if torques are not sensed."""
        if sense is not None and "torques" in sense:
            return ((sense["torques"].reshape(-1, 3, 3) / self.p.tau_ref) ** 2).sum(-1)
        off = (A.reshape(-1, 3, 3) - O[:, TIP].reshape(-1, 3, 3))
        return (off ** 2).sum(-1) / STEP_MAX ** 2

    def step(self, O, A, O2, sense, fs, think, call=None, fed=None, soothe=None):
        """One control step. fs (E,) fractional success (food); think (E,) imagination / THINK_REF; call (E,) bool; fed
        (E,) energy given by the parent; soothe (E,) healing multiplier. Returns what the body felt."""
        p, E = self.p, self.E
        call = np.zeros(E, bool) if call is None else call
        fed = np.zeros(E, np.float32) if fed is None else fed
        soothe = np.ones(E, np.float32) if soothe is None else soothe
        D0 = self.D()
        eff = self.effort(O, A, sense)                                           # (E, 3)
        force = sense["tip_force"] if sense is not None else np.zeros((E, 3), np.float32)
        speed = np.linalg.norm((O2[:, TIP] - O[:, TIP]).reshape(-1, 3, 3), axis=-1) / p.dt
        onset = (force > p.contact_on) & (self.prev_force <= p.contact_on)
        impact = (onset & (speed > p.v_imp)).astype(np.float32)
        de = -p.delta0 - p.k_m * eff.sum(-1) - p.k_t * think + p.k_f * fs - p.k_c * call + fed
        dw = (p.k_w * np.maximum(0, force - p.phi_comfort) / p.phi_ref + p.k_i * impact
              - p.eta * soothe[:, None] * (force <= p.contact_on))
        if self.invulnerable:                                     # the falsifier's body (math/17 §5 D): nothing is lost
            de = np.zeros(E, np.float32); dw = np.zeros((E, 3), np.float32)
        live = self.alive
        self.e = np.where(live, np.clip(self.e + de, 0, 1), self.e).astype(np.float32)
        self.w = np.where(live[:, None], np.clip(self.w + dw, 0, 1), self.w).astype(np.float32)
        died = live & ((self.e <= 0) | (self.w.max(1) >= 1))
        self.alive = live & ~died; self.deaths += int(died.sum())
        self.age += live.astype(np.float32); self.prev_force = force.astype(np.float32)
        return dict(D0=D0, D1=self.D(), e=self.e.copy(), w=self.w.copy(), de=np.where(live, de, 0).astype(np.float32),
                    dw=np.where(live[:, None], dw, 0).astype(np.float32), died=died, effort=eff, force=force,
                    impact=impact)

    def between_episodes(self):
        """A rest: wear heals a little, no food. Dead bodies are replaced by newborns."""
        self.w = np.clip(self.w - self.p.rest_heal, 0, 1).astype(np.float32)
        dead = ~self.alive
        if dead.any():
            self.e[dead] = self.p.e_born; self.w[dead] = 0; self.age[dead] = 0; self.alive[dead] = True
            self.lives += int(dead.sum())
        self.prev_force[:] = 0
        return dead

    def standard(self, age=float(LIFE)):
        """Every test episode starts from the same body (math/17 §1), so both arms of a comparison face the same body."""
        self.e[:] = self.p.e_test; self.w[:] = 0; self.age[:] = age; self.alive[:] = True; self.prev_force[:] = 0


# ------------------------------------------------------------------ what a command will feel like (interoception)
class BodySense(nn.Module):
    """Predicts, from a state and a fingertip command, the effort and the contact force of each finger: the body model's
    interoceptive half, so imagination can value plans by what they would do to the body."""

    def __init__(self, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(M.NB_IN, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 6))
        for nm, n in (("mu_in", M.NB_IN), ("sd_in", M.NB_IN), ("mu_out", 6), ("sc_out", 6)):
            self.register_buffer(nm, torch.zeros(n) if nm.startswith("mu") else torch.ones(n))

    def raw(self, s, a):
        return self.net((M.body_features(s, a) - self.mu_in) / self.sd_in)       # normalized prediction

    def forward(self, s, a):
        y = (self.raw(s, a) * self.sc_out + self.mu_out).clamp_min(0.0)
        return y[..., :3], y[..., 3:]                                            # effort (…, 3), force (…, 3)


def train_bodysense(bs, S, A, EFF, FORCE, dev, steps=1000, batch=2048, lr=1e-3, log=print, epochs=None):
    """Counted in gradient steps (like the affect system): a young MU's few transitions still get enough learning."""
    s, a = M._T(S, dev), M._T(A, dev)
    y = torch.cat([M._T(EFF, dev), M._T(FORCE, dev)], 1)
    with torch.no_grad():
        f = M.body_features(s, a); bs.mu_in.copy_(f.mean(0)); bs.sd_in.copy_(f.std(0).clamp_min(1e-3))
        bs.mu_out.copy_(y.mean(0)); bs.sc_out.copy_(y.std(0).clamp_min(1e-3))     # predict in normalized units
    opt = torch.optim.Adam(bs.parameters(), lr=lr); n = len(S); g = torch.Generator(device="cpu").manual_seed(0)
    for _ in range(steps):
        i = torch.randint(0, n, (min(batch, n),), generator=g).to(dev)
        loss = F.smooth_l1_loss(bs.raw(s[i], a[i]), (y[i] - bs.mu_out) / bs.sc_out)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    with torch.no_grad():
        e, fo = bs(s[:65536], a[:65536]); yy = y[:65536]
        r2 = 1 - ((torch.cat([e, fo], 1) - yy) ** 2).mean(0) / yy.var(0).clamp_min(1e-9)
    log("body sense fit, R^2 effort " + " ".join(f"{v:.2f}" for v in r2[:3].tolist()) + " | force "
        + " ".join(f"{v:.2f}" for v in r2[3:].tolist()))
    return r2


# ------------------------------------------------------------------ affect: emotion as the forecast of the body
def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class Affect(nn.Module):
    """h_t = GRU(h, x_t); z = [z_fast (2), z_slow (6)], z_slow a leaky mood (alpha). Heads read z (and nc context inputs)
    and a mental act and forecast the body: D at HORIZONS, a wear onset within 10 steps, death within 250. The forecast
    is factorized over the act's factors, g0(z, c) + sum_j g_j(z, c)[m_j], and comes from an ensemble of heads (their
    spread is its uncertainty).

    nc = 1 (OBS 5.142): the heads also read whether someone is there to answer a call. A call's worth hangs on it, and
    through z alone the act values averaged a call with the parent there and a call alone: grown, MU called a parent
    who was not there on 74% of its test decisions and spent 0.55 energy an episode on it. nc = 0: older minds."""

    NT = len(HORIZONS) + 2

    def __init__(self, nx=NX, dh=64, nf=2, ns=6, alpha=0.05, heads=5, hh=64, nc=0, eff_kc=0.0):
        super().__init__()
        self.dh, self.nf, self.ns, self.alpha, self.heads, self.nc = dh, nf, ns, alpha, heads, nc
        self.eff_kc = eff_kc        # > 0 (OBS 5.145): a call's certain cost (energy) counted exactly; the heads learn
                                    # only what it brings, which comes only through someone who hears it (gated by
                                    # the context), and a call is judged where its answer comes (10 steps)
        self.gru = nn.GRUCell(nx, dh); self.wf = nn.Linear(dh, nf); self.ws = nn.Linear(dh, ns)
        nz = nf + ns
        self.g0 = nn.ModuleList([_mlp(nz + nc, hh, self.NT) for _ in range(heads)])
        self.gj = nn.ModuleList([nn.ModuleList([_mlp(nz + nc, hh, n * self.NT) for n in NOPT]) for _ in range(heads)])
        self.register_buffer("mu_x", torch.zeros(nx)); self.register_buffer("sd_x", torch.ones(nx))
        self.fitted = False

    def _inp(self, z, c):
        """What the heads read: z, and the context c (..., nc) when they have one (None: no one there)."""
        if not self.nc:
            return z
        if c is None:
            c = torch.zeros(*z.shape[:-1], self.nc, device=z.device, dtype=z.dtype)
        return torch.cat([z, c.to(device=z.device, dtype=z.dtype).expand(*z.shape[:-1], self.nc)], -1)

    def init_state(self, E, dev):
        return torch.zeros(E, self.dh, device=dev), torch.zeros(E, self.ns, device=dev)

    def cell(self, x, h, zs):
        h = self.gru((x - self.mu_x) / self.sd_x, h)
        zs = (1 - self.alpha) * zs + self.alpha * torch.tanh(self.ws(h))
        return h, zs, torch.cat([torch.tanh(self.wf(h)), zs], -1)

    def contrib(self, z, c=None):
        """g0: (heads, E, NT); gj: list over factors of (heads, E, n_opt, NT). c (E, nc): the context (None: alone)."""
        u = self._inp(z, c)
        g0 = torch.stack([g(u) for g in self.g0])
        gj = [torch.stack([self.gj[k][j](u).unflatten(-1, (n, self.NT)) for k in range(self.heads)])
              for j, n in enumerate(NOPT)]
        if self.eff_kc and self.nc:       # OBS 5.145: what a call brings comes only through someone who hears it
            there = (torch.zeros(*z.shape[:-1], 1, device=z.device) if c is None else c[..., :1]).to(z.dtype)
            d = (gj[4][..., 1, :] - gj[4][..., 0, :]) * there[None]              # (heads, ..., NT): call - silent
            gj[4] = torch.stack([-d / 2, d / 2], -2)                              # alone: exactly nothing
        return g0, gj

    def predict(self, z, acts, decided=None, c=None):
        """z (..., 8), acts (..., 6) long -> (heads, ..., NT). The acts' terms count only where an act was just chosen
        (decided (...,) 0/1; None: everywhere): there z was formed before the act took effect, so g_j learns what the
        act does, given how MU feels, not what its effects already revealed (no leak through the inputs). c (..., nc):
        the context, for heads that read one."""
        g0, gj = self.contrib(z, c)
        out = g0
        per_factor = decided is not None and decided.dim() == acts.dim()          # (..., factors): which acts were tried
        for j, g in enumerate(gj):
            g = g - g.mean(-2, keepdim=True)                                      # an act's effect relative to its options
            idx = acts[..., j][None, ..., None, None].expand(self.heads, *acts.shape[:-1], 1, self.NT)
            term = torch.gather(g, -2, idx).squeeze(-2)
            if decided is not None:
                term = term * (decided[..., j] if per_factor else decided)[None, ..., None]
            out = out + term
        return out


def with_context(old, nc=1):
    """A copy of affect `old` whose heads also read nc context inputs, starting exactly where `old` was (the new inputs
    weigh 0): the same feeling (GRU, z), the same act values until a refit teaches them the context (OBS 5.142)."""
    new = Affect(nx=old.gru.input_size, dh=old.dh, nf=old.nf, ns=old.ns, alpha=old.alpha, heads=old.heads,
                 hh=old.g0[0][0].out_features, nc=old.nc + nc).to(old.mu_x.device)
    src, dst = old.state_dict(), new.state_dict()
    for k, v in src.items():
        if dst[k].shape == v.shape:
            dst[k] = v.clone()
        else:                                                    # a head's first layer: (hh, nz + nc_old) -> + nc
            w = torch.zeros_like(dst[k]); w[:, :v.shape[1]] = v; dst[k] = w
    new.load_state_dict(dst); new.fitted = old.fitted; new.eff_kc = old.eff_kc
    return new


def load_affect(ck, dev):
    """The affect saved in a mind checkpoint, with or without the heads' context (OBS 5.142), with its number of
    heads (a pooled committee has more, OBS 5.148)."""
    aff = Affect(nc=ck.get("affect_nc", 0), eff_kc=ck.get("affect_eff_kc", 0.0), heads=ck.get("affect_heads", 5)).to(dev)
    aff.load_state_dict(ck["affect"]); aff.fitted = ck["fitted"]
    return aff


def pool_affects(affs):
    """A committee (OBS 5.148): refits of the same life share its feeling (GRU, z); their heads, all of them, become one
    affect's ensemble, so a choice is the mean over every refit's beliefs instead of one refit's luck."""
    a0 = affs[0]
    for a in affs[1:]:
        same = all(torch.equal(x, y) for (k, x), (_, y) in zip(a.state_dict().items(), a0.state_dict().items())
                   if not k.startswith(("g0.", "gj.")))
        assert same and a.nc == a0.nc and a.eff_kc == a0.eff_kc, "a committee needs refits of the same feeling"
    new = Affect(nx=a0.gru.input_size, dh=a0.dh, nf=a0.nf, ns=a0.ns, alpha=a0.alpha, heads=sum(a.heads for a in affs),
                 hh=a0.g0[0][0].out_features, nc=a0.nc, eff_kc=a0.eff_kc).to(a0.mu_x.device)
    dst = new.state_dict()
    for k, v in a0.state_dict().items():
        if not k.startswith(("g0.", "gj.")):
            dst[k] = v.clone()
    new.load_state_dict(dst)
    new.g0 = nn.ModuleList([copy_module(h) for a in affs for h in a.g0])
    new.gj = nn.ModuleList([copy_module(h) for a in affs for h in a.gj])
    new.fitted = True
    return new


def copy_module(m):
    import copy as _copy
    return _copy.deepcopy(m)


class LifeRecorder:
    """Per robot slot, the life as a sequence: affect inputs x, the acts in force, drive D, wear increments; a death
    closes the life (and later lives in that slot are new sequences)."""

    def __init__(self, E):
        self.E = E; self.cur = [self._new() for _ in range(E)]; self.done = []

    @staticmethod
    def _new():
        return dict(x=[], a=[], D=[], wi=[], dec=[], ev=[], xm=[])

    def add(self, x, acts, D, wear_inc, active, decided, events=None, experiments=None):
        """x: the affect input at this step; acts: the acts in force for the next step; decided: acts chosen this step;
        events (E,) bitmask: 1 a shift of physics, 2 a held cube dropped (dated when the touch ended), 4 a care received,
        8 a shift first felt (the first touch of the cube after it) -- for the appraisal tests."""
        for i in np.nonzero(active)[0]:
            c = self.cur[i]; c["x"].append(x[i]); c["a"].append(acts[i]); c["D"].append(D[i]); c["wi"].append(wear_inc[i])
            c["dec"].append(float(decided[i])); c["ev"].append(0 if events is None else int(events[i]))
            c["xm"].append(0 if experiments is None else int(sum(int(b) << j for j, b in enumerate(experiments[i]))))

    def mark_back(self, i, k, bit):
        """Set event `bit` on robot i's record k steps back (1 = the latest), where the event really happened."""
        c = self.cur[i]["ev"]
        if 1 <= k <= len(c):
            c[-k] |= bit

    def death(self, idx):
        for i in idx:
            self._close(i, dead=True)

    def _close(self, i, dead):
        c = self.cur[i]
        if len(c["x"]) > 0:
            self.done.append(self._arr(c, dead))
        self.cur[i] = self._new()

    @staticmethod
    def _arr(c, dead):
        return dict(x=np.asarray(c["x"], np.float32), a=np.asarray(c["a"], np.int64), D=np.asarray(c["D"], np.float32),
                    wi=np.asarray(c["wi"], np.float32), dec=np.asarray(c["dec"], np.float32),
                    ev=np.asarray(c["ev"], np.int64), xm=np.asarray(c["xm"], np.int64), dead=dead)

    def segments(self):
        """Finished lives plus the open ones (an open life's distant targets are unknown and masked)."""
        return self.done + [self._arr(c, False) for c in self.cur if len(c["x"]) > 0]


def affect_targets(seg):
    """Targets for one life: D at t+k (1 after death; masked past the end of an open life), wear onset within 10 steps,
    death within 250."""
    T = len(seg["D"]); D = seg["D"]; Y = np.zeros((T, Affect.NT), np.float32); Mk = np.ones((T, Affect.NT), np.float32)
    for j, k in enumerate(HORIZONS):
        idx = np.arange(T) + k
        inside = idx < T
        Y[inside, j] = D[idx[inside]]
        if seg["dead"]:
            Y[~inside, j] = 1.0
        else:
            Mk[~inside, j] = 0.0
    wi = (seg["wi"] > 0.005).astype(np.float32); cs = np.concatenate([[0], np.cumsum(wi)])   # cs[k] = events before k
    tt = np.arange(T)
    Y[:, -2] = (cs[np.minimum(tt + 11, T)] - cs[np.minimum(tt + 1, T)]) > 0                  # an onset in (t, t + 10]
    if not seg["dead"]:
        Mk[np.arange(T) + 10 > T, -2] = 0
    Y[:, -1] = (seg["dead"] and True) * (np.arange(T) >= T - 250)
    if not seg["dead"]:
        Mk[np.arange(T) + 250 > T, -1] = 0
    return Y, Mk


def train_affect(aff, segments, dev, steps=1500, L=64, burn=16, batch=128, lr=1e-3, seed=0, log=print, dec_weight=10.0,
                 heads_only=False, factors=None, boot=False):
    """Self-supervised: the affect system learns to forecast its body. `steps` gradient steps on windows of burn + L
    steps drawn at random from the lives (BPTT; the first `burn` steps only warm the state). Counted in steps, not
    epochs: what each mental act does, given how MU feels, is an interaction that needs ~1,000+ steps to learn, however
    little data a young MU has (checked in scripts/check_mu4.py). Returns the mean loss of the last 100 steps.
    heads_only: the feeling (GRU, z) stays as it grew; only the forecast heads learn (a refit, OBS 5.142).
    factors: with heads_only, only these acts' heads learn (e.g. [4], the call); every other head stays as it was.
    boot: each head learns from its own resample of the lives (Poisson(1) weights per life; Osband et al. 2016), so
    their spread is what the data cannot decide and their mean a bagged estimate. Without it the heads see the same
    batches and agree even where refits disagree (OBS 5.142)."""
    rng = np.random.default_rng(seed)
    segs = [s for s in segments if len(s["D"]) > burn + 4]
    if not segs:
        return float("nan")
    bw = rng.poisson(1.0, (aff.heads, len(segs))).astype(np.float32) if boot else None
    if not aff.fitted:
        X = np.concatenate([s["x"] for s in segs])
        aff.mu_x.copy_(torch.as_tensor(X.mean(0))); aff.sd_x.copy_(torch.as_tensor(X.std(0).clip(1e-3)))
        aff.fitted = True
    tg = [affect_targets(s) for s in segs]
    lens = np.array([len(s["D"]) for s in segs]); pw = lens / lens.sum()
    if not heads_only:
        params = list(aff.parameters())
    elif factors is None:
        params = [p for k, p in aff.named_parameters() if k.startswith(("g0.", "gj."))]
    else:                                                       # gj.<head>.<factor>.<layer>...: one act's heads only
        params = [p for k, p in aff.named_parameters() if k.startswith("gj.") and int(k.split(".")[2]) in set(factors)]
    opt = torch.optim.Adam(params, lr=lr); W = burn + L; last = []
    nx = aff.gru.input_size; x_present = nx - 2       # MU v4's NX; MU-3 feels more (cw_mind3.NX3), present stays there
    for step in range(steps):
        chunk = []
        for i in rng.choice(len(segs), batch, p=pw):
            chunk.append((i, int(rng.integers(0, max(1, lens[i] - burn - 4)))))
        n = len(chunk)
        X = np.zeros((W, n, nx), np.float32); A = np.zeros((W, n, len(NOPT)), np.int64)
        Y = np.zeros((W, n, Affect.NT), np.float32); Mk = np.zeros((W, n, Affect.NT), np.float32)
        Dc = np.zeros((W, n), np.float32); Xm = np.zeros((W, n, len(NOPT)), np.float32)
        for c, (i, t) in enumerate(chunk):
            s, (y, mk) = segs[i], tg[i]; e = min(t + W, len(s["D"])); m = e - t
            X[:m, c], A[:m, c], Y[:m, c], Mk[:m, c] = s["x"][t:e], s["a"][t:e], y[t:e], mk[t:e]
            Dc[:m, c] = s["dec"][t:e] if "dec" in s else 1.0
            if "xm" in s and len(s["xm"]):                       # experiments: the acts drawn at random (OBS 5.137)
                Xm[:m, c] = (s["xm"][t:e, None] >> np.arange(len(NOPT))) & 1
            else:                                                # older lives: every decided act counts (as before)
                Xm[:m, c] = 1.0
        Mk[:burn] = 0
        X, A, Y, Mk, Dc, Xm = (torch.as_tensor(v, device=dev) for v in (X, A, Y, Mk, Dc, Xm))
        h, zs = aff.init_state(n, dev); Z = []
        with torch.set_grad_enabled(not heads_only):
            for t in range(W):
                h, zs, z = aff.cell(X[t], h, zs); Z.append(z)
        C = X[..., x_present:x_present + 1] if aff.nc else None                 # someone there (the heads' context)
        if aff.eff_kc:                    # a call's certain cost is known, not learned: the heads see D without it
            Y = Y.clone(); called = ((A[..., 4] == 1) & (Dc > 0)).float()
            Y[..., :len(HORIZONS)] -= ((1 - X[..., 0]) * aff.eff_kc * called)[..., None]   # dD = (1 - e) de
        P = aff.predict(torch.stack(Z), A, Dc[..., None] * Xm, c=C)              # (heads, W, n, NT)
        nh = len(HORIZONS)
        reg = (P[..., :nh] - Y[None, ..., :nh]) ** 2
        cls = F.binary_cross_entropy_with_logits(P[..., nh:], Y[None, ..., nh:].expand_as(P[..., nh:]), reduction="none")
        wt = Mk * (1 + (dec_weight - 1) * Dc[..., None])                          # decisions are a tenth of the steps:
        if bw is None:                                                            # weigh them up
            loss = ((torch.cat([reg, cls], -1) * wt[None]).sum() / wt.sum().clamp_min(1) / aff.heads)
        else:                                                                     # each head its own resample
            wb = wt[None] * torch.as_tensor(bw[:, [i for i, _ in chunk]], device=dev)[:, None, :, None]
            loss = ((torch.cat([reg, cls], -1) * wb).sum((1, 2, 3)) / wb.sum((1, 2, 3)).clamp_min(1)).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        last.append(float(loss.detach())); last = last[-100:]
    log(f"affect fit on {len(segs)} lives ({int(lens.sum())} steps), {steps} steps: loss {np.mean(last):.5f}")
    return float(np.mean(last))


@torch.no_grad()
def choose_acts(aff, z, age, rng, beta0=0.5, age_scale=LIFE / 2, eps0=0.05, eps1=0.01, k=(1, 2, 3), c=None, e=None,
                safe=None):
    """Each factor's option with the lowest forecast drive, averaged over horizons HORIZONS[k] (10, 50 and 250 steps:
    food from success comes slowly, so 10 steps alone see the cost of thinking but not its use; OBS 5.121).
    A young MU acts on one of its beliefs drawn at random, a grown one on their mean: with chance 2 beta0 x young(age),
    the forecast is one ensemble head picked at random (posterior sampling; Osband et al. 2016). It explores where its
    beliefs disagree, without the optimism bonus's pull toward the act it knows least, which made newborns call
    whenever a call's worth was uncertain (OBS 5.123). Plus a little chance (5% per factor when newborn, 1% grown;
    20% until OBS 5.129, which made a newborn let go of a held cube or call at random). beta0 = 0: the mean (tests).
    c (E, nc): the context, for heads that read one (OBS 5.142).
    e (E,): energy, for an affect that counts a call's certain cost exactly (aff.eff_kc > 0, OBS 5.145): the call is
    judged at 10 steps (its answer comes within the decision), and its cost (1 - e) k_c in drive is added to it.
    safe (kappa, OBS 5.149): acting on its beliefs' mean, MU leaves an act's default only for an option its heads agree
    is better beyond their spread (mean + kappa sd of the difference < 0; safe policy improvement, Laroche et al. 2019).
    Its heads then should be a committee of fits (pool_affects), whose spread is how much the evidence decides; it can
    lose to its default only by chance, and keeps the gains the evidence is sure of."""
    k = list(np.atleast_1d(k))
    eff = float(getattr(aff, "eff_kc", 0.0) or 0.0)
    if eff and e is None:
        raise ValueError("an affect with an exact call cost needs the energy (e) to choose")
    _, gj = aff.contrib(z, c)
    E = len(z); a = np.zeros((E, len(NOPT)), np.int64)
    young = np.exp(-np.asarray(age, np.float32) / age_scale)
    draw = torch.as_tensor(rng.uniform(0, 1, E) < np.clip(2 * beta0 * young, 0, 1), device=z.device)[:, None]
    head = torch.as_tensor(rng.integers(0, aff.heads, E), device=z.device); rows = torch.arange(E, device=z.device)
    eps = eps1 + (eps0 - eps1) * young
    for j, g in enumerate(gj):
        cj = (g - g.mean(-2, keepdim=True))[..., [1] if (eff and j == 4) else k].mean(-1)   # (heads, E, n_opt)
        if eff and j == 4:                                                      # silent 0, call 1: the call's cost
            dD = (1 - torch.as_tensor(np.asarray(e, np.float32), device=z.device)) * eff
            cj = cj + dD[None, :, None] * torch.tensor([-0.5, 0.5], device=z.device)
        mean_score = cj.mean(0)
        if safe is not None and cj.shape[0] > 1:                                # only confident departures
            dflt = DEFAULT_ACTS[j]
            d = cj - cj[..., dflt:dflt + 1]                                       # (heads, E, n_opt): < 0 = better
            sure = (d.mean(0) + safe * d.std(0)) < 0
            sure[:, dflt] = True
            mean_score = torch.where(sure, d.mean(0), torch.full_like(mean_score, float("inf")))
        score = torch.where(draw, cj[head, rows], mean_score)
        a[:, j] = score.argmin(-1).cpu().numpy()
        r = rng.uniform(0, 1, E) < eps
        a[r, j] = rng.integers(0, NOPT[j], int(r.sum()))
    return a


def slip_update(O, O2, tip_force_cube, extra, gain=0.002, cap=0.012, drop=0.001):
    """The slip reflex's state (OBS 5.147; grip-load coupling, Johansson & Westling 1984): while two or more fingertips
    hold the cube off the floor and it sinks against them (more than `drop` m in a step), the grip tightens by `gain`
    (m), up to `cap`; letting go resets it. Returns (extra (E,), slipped (E,) bool)."""
    hold = (np.asarray(tip_force_cube) > 0.2).sum(1) >= 2
    lifted = (O2[:, CPOS][:, 2] - O2[:, CSIZE][:, 0] / 2) > 0.005
    dz_cube = O2[:, CPOS][:, 2] - O[:, CPOS][:, 2]
    dz_tips = (O2[:, TIP].reshape(-1, 3, 3)[..., 2] - O[:, TIP].reshape(-1, 3, 3)[..., 2]).mean(1)
    slipped = hold & lifted & (dz_cube - dz_tips < -drop)
    extra = np.where(hold, np.minimum(np.asarray(extra, np.float32) + gain * slipped, cap), 0.0).astype(np.float32)
    return extra, slipped


def slip_squeeze(targets, O, extra):
    """Each fingertip target moved `extra` (E,) further in, toward the cube's vertical axis (the grip's own direction):
    the reflex acts beneath the plan, which still sets the grip."""
    t3 = np.array(targets, np.float32).reshape(-1, 3, 3)
    rel = t3[..., :2] - O[:, CPOS][:, None, :2]
    u = rel / np.maximum(np.linalg.norm(rel, axis=-1, keepdims=True), 1e-3)
    t3[..., :2] -= u * np.asarray(extra, np.float32)[:, None, None]
    return np.clip(t3.reshape(-1, 9), LOW, HIGH).astype(np.float32)


def rule_acts(energy, touching, present, e_deep=0.5, e_call=0.5):
    """The mental acts by a plain rule of thumb on the same body signals, instead of emotion (the competitor that asks
    whether emotion is more than a sensible rule; OBS 5.142). Imagine at the deepest tier while energy allows
    (e >= e_deep), at the default below; call only when hungry (e < e_call) and someone is there; hold the cube while two
    or more fingertips touch it; every other act at its default. The thresholds are set in advance (the middle of the
    energy range), never tuned on a test."""
    e = np.asarray(energy, np.float32)
    a = np.tile(np.asarray(DEFAULT_ACTS), (len(e), 1))
    a[:, 0] = np.where(e >= e_deep, len(THINK) - 1, 1)
    a[:, 3] = np.asarray(touching, bool).astype(np.int64)
    a[:, 4] = ((e < e_call) & (np.asarray(present, np.float32) > 0.5)).astype(np.int64)
    return a


# ------------------------------------------------------------------ memory: what each touch did to the body
class TouchMemory:
    """One-shot memory of touches, in felt kinds (IDEA.md's foundation; math/14). A kind is a cluster of felt situations
    (the world half of the felt context and the cube's size). Per kind: the grip that held and the chance of a drop,
    each learned with the change-point rate eta = Omega + (1 - Omega) v / (v + r) (Nassar et al. 2010): a first touch is
    believed, consistent ones are averaged, a changed meaning is relearned at once. Emotion sets the hazard of change
    (doubt) and how strongly a touch is written (salience)."""

    def __init__(self, dk, max_kinds=64, radius=1.0, hazard0=0.05):
        self.dk, self.max_kinds, self.radius, self.hazard0 = dk, max_kinds, radius, hazard0
        self.protos = np.zeros((0, dk), np.float32); self.n = np.zeros(0)
        self.grip = np.zeros(0); self.vg = np.zeros(0)                          # grip that held (m) and its variance
        self.pdrop = np.zeros(0); self.vp = np.zeros(0)
        self.events = 0; self.log = []

    def kind_of(self, keys, create=True):
        out = np.full(len(keys), -1)
        for i, k in enumerate(keys):
            if len(self.protos):
                d = np.linalg.norm(self.protos - k, axis=1); j = int(d.argmin())
                if d[j] <= self.radius or len(self.protos) >= self.max_kinds:            # a known kind (or the
                    out[i] = j                                                          # nearest, when full)
                    self.protos[j] += 0.1 * (k - self.protos[j])
                    continue
            if create and len(self.protos) < self.max_kinds:
                self.protos = np.vstack([self.protos, k[None]]); self.n = np.append(self.n, 0)
                self.grip = np.append(self.grip, 0.004); self.vg = np.append(self.vg, 0.01 ** 2)   # uninformative
                self.pdrop = np.append(self.pdrop, 0.5); self.vp = np.append(self.vp, 0.25)
                out[i] = len(self.protos) - 1
        return out

    @staticmethod
    def _cp(mu, v, y, r, hazard, span):
        """One change-point update (math/14): Omega = P(changed | y), eta, new mean and variance."""
        lik = math.exp(-0.5 * (y - mu) ** 2 / (v + r)) / math.sqrt(2 * math.pi * (v + r))
        om = hazard / span / (hazard / span + (1 - hazard) * lik)
        eta = om + (1 - om) * v / (v + r)
        return mu + eta * (y - mu), (1 - eta) * v + eta * r + om * (span / 4) ** 2 * 0.1, om, eta

    def write(self, kind, grip_used, dropped, held, salience=0.0, hazard=None):
        """A touch of `kind` ended. grip_used: the grip set-point it used (m); dropped: the cube fell; held: it was lifted
        and kept. Returns memory's surprise Omega."""
        hz = self.hazard0 if hazard is None else float(hazard)
        k = kind; self.n[k] += 1; self.events += 1
        gain = 1.0 if self.n[k] == 1 else min(1.0, 0.5 + salience)              # a first touch is believed in full
        mu, v, om_p, eta = self._cp(self.pdrop[k], self.vp[k], float(dropped), 0.25, hz, 1.0)
        self.pdrop[k] = self.pdrop[k] + gain * (mu - self.pdrop[k]); self.vp[k] = v
        om_g = 0.0
        if held:
            mu, v, om_g, eta = self._cp(self.grip[k], self.vg[k], float(grip_used), 0.002 ** 2, hz, 0.025)
            self.grip[k] = self.grip[k] + gain * (mu - self.grip[k]); self.vg[k] = v
        om = max(om_p, om_g); self.log.append((k, float(grip_used), bool(dropped), bool(held), om))
        return om

    def recall(self, kinds):
        """Per robot: (p_drop, grip that held, its spread, known)."""
        ok = (kinds >= 0) & (kinds < len(self.protos))
        kk = np.where(ok, kinds, 0)
        known = ok & (self.n[kk] > 0 if len(self.n) else np.zeros(len(kinds), bool))
        f = lambda arr, d: np.where(known, arr[kk] if len(arr) else d, d)
        return (f(self.pdrop, 0.5).astype(np.float32), f(self.grip, 0.004).astype(np.float32),
                np.sqrt(f(self.vg, 0.004 ** 2)).astype(np.float32), known)


class Doubt(nn.Module):
    """Emotion -> memory (math/14): q = sigma(w . [h, z] + b), the chance that a kind's meaning has changed, fitted to
    memory's own surprises. It is the hazard memory's change-point rule uses."""

    def __init__(self, n_in):
        super().__init__(); self.lin = nn.Linear(n_in, 1)
        nn.init.zeros_(self.lin.weight); nn.init.constant_(self.lin.bias, math.log(0.05 / 0.95))

    def forward(self, hz):
        return torch.sigmoid(self.lin(hz)).squeeze(-1)


def fit_doubt(doubt, HZ, changed, epochs=200, lr=0.05):
    if len(HZ) < 20 or changed.sum() < 2:
        return
    x = torch.as_tensor(np.asarray(HZ, np.float32)); y = torch.as_tensor(np.asarray(changed, np.float32))
    opt = torch.optim.Adam(doubt.parameters(), lr=lr)
    for _ in range(epochs):
        loss = F.binary_cross_entropy(doubt(x).clamp(1e-4, 1 - 1e-4), y) + 1e-3 * doubt.lin.weight.pow(2).sum()
        opt.zero_grad(); loss.backward(); opt.step()


# ------------------------------------------------------------------ the parent of generation 0 (math/10 on the robot)
class Caregiver:
    """Hears one bit (the call) and the child's age; never the child's body. Chooses none / feed / soothe / guide by the
    child's relief it has learned to expect (mean drive reduction over the next 50 steps, by kind of care and age band),
    minus a care cost that rises with the child's age. never=True: a parent who never answers (the control).
    feed: a meal, of which the child eats this share of its own hunger, feed x (1 - e): its body, not the parent,
    sets the intake. So a fed call's worth grows with need while its cost does not (OBS 5.121), the single crossing
    that makes calls honest.
    It knows where the child is, though never its body: it keeps a record of what helped for each scene (context(),
    the task), since a meal saves a starving picker and barely matters to a fed pusher (OBS 5.132)."""

    KINDS = ("none", "feed", "soothe", "guide")

    def __init__(self, cost=(0.0, 0.01, 0.01, 0.02), lam0=0.2, lam1=10.0, age_scale=float(LIFE), feed=0.5, eps=0.1,
                 never=False, guide_ok=True, rng=None):
        self.cost, self.lam0, self.lam1, self.age_scale, self.feed_amt = cost, lam0, lam1, age_scale, feed
        self.eps, self.never, self.guide_ok = eps, never, guide_ok
        self.rng = rng or np.random.default_rng(0)
        self.prior = np.array([0.0, 0.05, 0.02, 0.05])
        self.tables = {}; self.context(None)

    def context(self, ctx):
        """Where the child is (the scene): relief by kind and age band, and calls heard by age band, are kept per scene."""
        if ctx not in self.tables:
            self.tables[ctx] = dict(sum=np.zeros((4, 4)), cnt=np.ones((4, 4)) * 1e-3, heard=np.zeros(4))
        t = self.tables[ctx]; self.sum, self.cnt, self.heard, self.ctx = t["sum"], t["cnt"], t["heard"], ctx

    def band(self, age):
        return np.clip((np.asarray(age) / self.age_scale * 4).astype(int), 0, 3)

    def lam(self, age):
        return self.lam0 + (self.lam1 - self.lam0) * np.clip(np.asarray(age) / self.age_scale, 0, 1)

    def respond(self, call, age):
        """call (E,) bool -> care (E,) in 0..3."""
        out = np.zeros(len(call), np.int64)
        if self.never:
            return out
        b = self.band(age)
        for i in np.nonzero(call)[0]:
            exp = np.where(self.cnt[:, b[i]] > 1, self.sum[:, b[i]] / self.cnt[:, b[i]], self.prior)
            val = exp - self.lam(age[i]) * np.asarray(self.cost)
            if not self.guide_ok:
                val[3] = -np.inf
            eps = self.eps / (1 + self.heard[b[i]] / 50)       # it tries things while it knows little of this age, then
            self.heard[b[i]] += 1                              # not: chance care is no free lunch for a grown child
            out[i] = int(val.argmax()) if self.rng.uniform() > eps else int(self.rng.integers(0, 4 if self.guide_ok else 3))
        return out

    def learn(self, kind, age, relief):
        b = self.band(age)
        for k, bb, r in zip(np.atleast_1d(kind), np.atleast_1d(b), np.atleast_1d(relief)):
            self.sum[k, bb] += r; self.cnt[k, bb] += 1


# ------------------------------------------------------------------ imagination valued by the body
class Imagine4(M.Imagine):
    """Imagination as before, plus (a) plans valued by what they would do to the body (energy and wear over the horizon,
    through BodySense; a convex average of drive, math/02), (b) a per-robot grip floor (hold, and memory's grip before a
    lift), (c) planning per robot at its own depth (the think act), in padded groups so recorded graphs are reused."""

    def __init__(self, m, dev, bodysense=None, body_p=None, lam_body=50.0, **kw):
        super().__init__(m, dev, **kw)
        self.bs, self.bp, self.lam_body = bodysense, body_p or BodyParams(), lam_body

    def plan_subset(self, idx, s0, gp, gq, z, risk, aim, jumping, N, iters, elite, floor=None, body=None):
        """Plan only robots idx (a tensor) with N plans x iters rounds; their CEM means live in self.mean (E_all, H, D).
        Returns targets (n, 9) and the imagined final goal error (n,)."""
        n = len(idx); dev, H, D = self.dev, self.H, self.D
        size = 1 << max(3, (n - 1).bit_length())                                 # pad to a power of two (graph reuse)
        pad = torch.cat([idx, idx[-1:].expand(size - n)]) if size > n else idx
        sel = lambda x: None if x is None else x[pad]
        S0, GP, GQ_, Z, R, AIM, J, BODY = (sel(x) for x in (s0, gp, gq, z, risk, aim, jumping, body))
        mean = torch.cat([self.mean[pad][:, 1:], torch.zeros(size, 1, D, device=dev)], 1)
        std = self.std0.expand(size, H, D).clone()
        lo = None if floor is None else floor[pad]
        best, best_err = None, None; bc = []
        for _ in range(iters):
            eps = (M.colored_noise((size, N, D, H), self.beta, dev).transpose(-1, -2) if self.beta > 0
                   else torch.randn(size, N, H, D, device=dev))
            moves = mean.unsqueeze(1) + std.unsqueeze(1) * eps
            moves = torch.maximum(torch.minimum(moves, self.lim), -self.lim)
            moves[:, 0] = mean
            if lo is not None and self.grip:                                      # the grip held at least this firm
                moves[..., 4] = torch.maximum(moves[..., 4], lo[:, None, None])
            cost, err = self._rollout4(S0, moves, GP, GQ_, Z, R, AIM, J, BODY)
            bc.append(cost.min(1).values)
            el = cost.topk(min(elite, N), dim=1, largest=False).indices
            em = torch.gather(moves, 1, el[:, :, None, None].expand(-1, -1, H, D))
            mean = 0.2 * mean + 0.8 * em.mean(1); std = 0.2 * std + 0.8 * em.std(1).nan_to_num(0.0)
            best = em[:, 0]; best_err = torch.gather(err, 1, el[:, :1])[:, 0]
        self.mean[idx] = mean[:n]
        first = M.synergy_moves(S0[:n], best[:n, 0], self.grip, self.smax) if self.synergy else best[:n, 0]
        # unsettled: what the last round of imagination still gained, relative to the plan's cost. The marginal value of
        # thinking more, which the mind can feel (rational metareasoning; Lieder & Griffiths 2017; OBS 5.126)
        uns = (((bc[-2] - bc[-1]) / (bc[-2].abs() + 1e-6)).clamp(0, 1) if len(bc) > 1
               else torch.zeros_like(bc[-1]))
        return (S0[:n, D_TIP] + first).clamp(self.lo, self.hi), best_err[:n], best[:n], uns[:n]

    def _rollout4(self, s0, moves, gp, gq, z, risk, aim, jumping, body):
        if not self.graph:
            return self.rollout4(s0, moves, gp, gq, z, risk, aim, jumping, body)
        args = (s0, moves, gp, gq, z, risk, aim, jumping, body)
        key = ("r4",) + tuple(moves.shape) + tuple(x is None for x in args)
        if key not in self.graphs:
            bufs = [None if x is None else x.clone() for x in args]
            side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    self.rollout4(*bufs)
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with M.no_gc(), torch.cuda.graph(g):
                out = self.rollout4(*bufs)
            self.graphs[key] = (g, bufs, out)
        g, bufs, out = self.graphs[key]
        for b, x in zip(bufs, args):
            if b is not None:
                b.copy_(x)
        g.replay()
        return out

    def rollout4(self, s0, moves, gp, gq, z, risk, aim, jumping, body):
        """M.Imagine.rollout plus the body's value of each plan (a convex average of imagined drive over the horizon)."""
        E, N, H, _ = moves.shape; K = self.k_plan or self.m.k; B = E * N; p = self.bp
        s = s0[:, None].expand(E, N, NS).reshape(1, B, NS).expand(K, -1, -1).contiguous()
        rep = lambda x: x[:, None].expand(E, N, *x.shape[1:]).reshape(1, B, *x.shape[1:])
        g_p, g_q = rep(gp), rep(gq)
        zz = rep(z) if self.m.dz else None
        mv = moves.reshape(B, H, moves.shape[-1])
        total = torch.zeros(K, B, device=s0.device); move_pen = 0.0
        cur = torch.zeros(B, device=s0.device)
        jump = rep(jumping.float())[0] if jumping is not None else None
        aims = rep(aim) if aim is not None else None
        if body is not None:
            bb = rep(body)[0]
            e = bb[:, 0][None].expand(K, -1).clone(); w = bb[:, 1:][None].expand(K, -1, -1).clone()
            dsum = torch.zeros(K, B, device=s0.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp, cache_enabled=not self.graph):
            for t in range(H):
                mv_t = M.synergy_moves(s, mv[None, :, t], self.grip, self.smax) if self.synergy else mv[None, :, t]
                move_pen = move_pen + (mv_t ** 2).sum(-1)
                tgt = (s[..., D_TIP] + mv_t).clamp(self.lo, self.hi)
                s_prev = s
                s = self.stepf(s, tgt, zz)
                c, err, h = self.goal_cost(s, g_p, g_q)
                if jump is not None:
                    tips = s[..., D_TIP].unflatten(-1, (3, 3))
                    c_aim = (tips - aims).norm(dim=-1).mean(-1)
                    c = torch.where(jump[None] > 0, c_aim + self.w["goal"] * err, c)
                total = total + c * (1.0 if t < H - 1 else 3.0)
                if risk is not None:
                    cur = cur + s[..., D_CPOS].std(0).sum(-1)
                if body is not None:                                             # what this step would do to the body
                    if self.bs is not None:
                        eff, frc = self.bs(s_prev, tgt)
                        eff, frc = eff.float(), frc.float()
                    else:
                        eff = ((tgt - s_prev[..., D_TIP]).unflatten(-1, (3, 3)) ** 2).sum(-1).float() / STEP_MAX ** 2
                        frc = torch.zeros_like(eff)
                    cg = (s[..., D_CPOS] - g_p).norm(dim=-1).float()
                    cr = M.sym_angle(s[..., D_CQ], g_q, self.sym).float()
                    food = (1 - cg / (2 * h.float())).clamp(0, 1) * (1 - cr / (math.pi / 4)).clamp(0, 1)
                    e = (e - p.delta0 - p.k_m * eff.sum(-1) + p.k_f * food).clamp(0, 1)
                    w = (w + p.k_w * (frc - p.phi_comfort).clamp(min=0) / p.phi_ref).clamp(0, 1)
                    dsum = dsum + 0.5 * ((1 - e) ** 2 + (w ** 2).mean(-1))
        total = total.mean(0) + self.w["move"] * move_pen.mean(0) / STEP_MAX ** 2
        if risk is not None:
            total = total + rep(risk[:, None])[0, :, 0] * cur
        if body is not None:
            total = total + self.lam_body * (dsum / H).mean(0)
        return total.reshape(E, N), err.mean(0).reshape(E, N)


# ------------------------------------------------------------------ the mind
class Mind4(M.Mind):
    """One MU for E robots, with a body, emotion grown from it, memory in parallel, and mental acts. Inherits feel, the
    approach and the jump (now a mental act) from M.Mind; its designed caution and frustration timer are gone.

    fixed: act always with DEFAULT_ACTS (MU v2.4 under the same body: the comparison arm).
    rule: the mental acts by rule_acts, a plain rule of thumb on the same body signals (the competitor, OBS 5.142).
    lesion: None | "z_mean" (z clamped to `z_ref`) | "z_shuffle" (z permuted across robots) | "memory_off" | "link_off"
    (emotion no longer sets memory's doubt)."""

    def __init__(self, m, dev, E, affect=None, bodysense=None, memory=None, doubt=None, body_p=None, fixed=False,
                 lesion=None, z_ref=None, lam_body=50.0, risk_scale=0.5, d_hold=0.008, grip_margin=0.002,
                 decide_every=10, seed=0, explore=True, q_exp=0.1, fixed_acts=None, rule=False, slip_reflex=False,
                 safe=None, q_exp_young=None, **kw):
        kw = dict(kw); kw["emotion"] = False
        imag_kw = {k: kw.pop(k) for k in ("w_tip", "w_goal", "w_rot", "w_move", "w_cur") if k in kw}
        super().__init__(m, dev, E, **kw)
        old = self.imag
        self.imag = Imagine4(m, dev, bodysense=bodysense, body_p=body_p, lam_body=lam_body, H=old.H, N=old.N,
                             iters=old.iters, elite=old.elite, synergy=("grip_face" if old.grip == "face" else "grip" if old.grip else old.synergy),
                             tip_near=old.tip_near, fine_near=old.fine_near, fine_min=old.fine_min,
                             rot_near=old.rot_near, w_rot_near=old.w_rot_near, k_plan=old.k_plan, beta=old.beta,
                             step_max=old.smax, finger_scale=kw.get("finger_scale", 1.0), **imag_kw)   # (passed on
        self.imag.stepf = old.stepf                                                    # since OBS 5.134)
        self.imag.caution_mode = "motion"
        self.affect, self.memory, self.doubt = affect, memory, doubt
        self.fixed, self.lesion, self.z_ref = fixed, lesion, z_ref
        self.risk_scale, self.d_hold, self.grip_margin, self.decide_every = risk_scale, d_hold, grip_margin, decide_every
        self.explore = explore      # False (tests, tracking): a grown MU acts on what it knows, no optimism or chance
        self.q_exp = q_exp          # in life: the chance that each mental act is an experiment (drawn at random)
        self.q_exp_young = q_exp_young  # OBS 5.149: a newborn's chance, decaying to q_exp with age (more evidence early)
        self.fixed_acts = DEFAULT_ACTS if fixed_acts is None else list(fixed_acts)   # what a fixed mind always does
        self.rule = rule
        self.slip_reflex = slip_reflex  # OBS 5.147: the grip tightens while a held cube slips (slip_update)
        self.safe = safe                # OBS 5.149: leave a default act only on confident evidence (choose_acts)
        self.rng = np.random.default_rng(seed)
        self.reset4()

    def reset4(self):
        E, dev = self.E, self.dev
        self.t = 0; self.acts = np.tile(np.asarray(DEFAULT_ACTS), (E, 1))
        self.h, self.zs = self.affect.init_state(E, dev) if self.affect is not None else (None, None)
        self.zv = torch.zeros(E, 8, device=dev)
        self.think = np.zeros(E, np.float32); self.call = np.zeros(E, bool)
        self.sur_b = np.zeros(E, np.float32); self.sur_w = np.zeros(E, np.float32)
        self.kind = np.full(E, -1); self.touch_t = np.full(E, -1); self.touch_grip = [[] for _ in range(E)]
        self.lifted = np.zeros(E, bool); self.pending = {}; self.mem_om = np.zeros(E, np.float32)
        self.touch_hz = [None] * E; self.doubt_data = []
        self.x_last = np.zeros((E, NX), np.float32); self.age = np.zeros(E, np.float32)
        self.present = np.zeros(E, np.float32)        # is someone there to answer a call (set by the life; 0 alone)
        self.unsettled = np.zeros(E, np.float32)      # how much the plan still improved in its last round of thought
        self.exp = np.zeros((E, len(NOPT)), bool)     # which of this decision's acts were experiments
        self.guided_now = np.zeros(E, bool)           # this step's hand was the parent's (set by the life)
        self.touch_guided = np.zeros(E, bool)         # a touch held, at any moment, by a guiding hand
        self.n_obs = 0; self.drop_lag = np.zeros(E, int)   # steps since the dropped touch ended (dates the drop event)
        self.last_p = torch.zeros(E, self.imag.D, device=dev)                     # each robot's executed plan step
        self.e_now = np.ones(E, np.float32); self.touch_now = np.zeros(E, bool)  # what the rule arm reads
        self.grip_extra = np.zeros(E, np.float32); self.slips = 0                  # the slip reflex (OBS 5.147)

    def z_used(self):
        """z as the acts and memory see it, under a lesion."""
        z = self.zv
        if self.lesion == "z_mean" and self.z_ref is not None:
            return torch.as_tensor(self.z_ref, device=self.dev, dtype=z.dtype).expand_as(z)
        if self.lesion == "z_shuffle":
            return z[torch.as_tensor(self.rng.permutation(len(z)), device=self.dev)]
        return z

    def context(self):
        """What the act values read besides the feeling, for heads that read it: is someone there (OBS 5.142)."""
        if self.affect is None or not getattr(self.affect, "nc", 0):
            return None
        return torch.as_tensor(self.present, device=self.dev, dtype=torch.float32)[:, None]

    def _decide(self, s0, gp, age):
        """The mental acts for the next period. In life (explore), each act is also an experiment with chance q_exp: drawn
        at random and flagged (self.exp), and only these teach emotion what an act does. Acts chosen by emotion itself
        depend on how things are going, so their outcomes confound the act with the situation (OBS 5.137)."""
        self.exp = np.zeros((self.E, len(NOPT)), bool)
        if self.rule:
            new = rule_acts(self.e_now, self.touch_now, self.present); q = 0.0
        elif self.fixed or self.affect is None or not self.affect.fitted:
            new = np.tile(np.asarray(self.fixed_acts if self.fixed else DEFAULT_ACTS), (self.E, 1)); q = 0.2
        else:
            new = choose_acts(self.affect, self.z_used(), age, self.rng, beta0=0.5 if self.explore else 0.0,
                              eps0=0.0, eps1=0.0, c=self.context(), e=self.e_now, safe=self.safe); q = self.q_exp
            if self.q_exp_young is not None:                                    # young: more acts are experiments
                young = np.exp(-np.asarray(age, np.float32) / (LIFE / 2))[:, None]
                q = self.q_exp + (self.q_exp_young - self.q_exp) * young
        if self.explore and not self.fixed and not self.rule and self.affect is not None:
            r = self.rng.uniform(0, 1, new.shape) < q
            new[r] = (self.rng.integers(0, 1 << 30, new.shape) % np.asarray(NOPT))[r]
            self.exp = r
        held = new[:, 3] == 1
        new[held, 5] = 0                              # a hold does not let go in the same breath (OBS 5.129)
        self.exp[held, 5] = False                     # (so letting go is no experiment while holding)
        go = np.nonzero(new[:, 5] == 1)[0]                                         # let go: approach anew
        if len(go):
            self.jump(torch.as_tensor(go, device=self.dev), s0, gp)
        self.acts = new

    @torch.no_grad()
    def act(self, O, body=None, age=None, touching=None, only=None):
        """O (E, obs). body (E, 4) energy and wear (None: no body value). touching (E,) bool: the fingers on the cube.
        only (E,) bool: plan for these robots alone (a parent's guiding hand); the others' targets are zero.
        Returns fingertip targets (E, 9); self.think holds each robot's imagination / THINK_REF."""
        s0 = M._T(dyn_state(O), self.dev)
        gp, gq = M._T(O[:, GPOS], self.dev), M._T(O[:, GQ], self.dev)
        self.age = np.zeros(self.E, np.float32) if age is None else np.asarray(age, np.float32)
        if body is not None:
            self.e_now = np.asarray(body, np.float32)[:, 0]
        self.touch_now = np.zeros(self.E, bool) if touching is None else np.asarray(touching, bool)
        self.decided = np.full(self.E, self.t % self.decide_every == 0)          # acts chosen now, from z before them
        if self.decided[0]:
            self._decide(s0, gp, self.age)
        self.t += 1
        if self.imag.mean is None or self.imag.mean.shape[0] != self.E:
            self.imag.mean = torch.zeros(self.E, self.imag.H, self.imag.D, device=self.dev)
        risk = torch.as_tensor(self.risk_scale * np.asarray(RISK)[self.acts[:, 1]], device=self.dev, dtype=torch.float32)
        floor = np.full(self.E, -1.0, np.float32)
        floor[self.acts[:, 3] == 1] = self.d_hold                                 # hold: a grip that lifts (8 mm,
                                                                                  # OBS 5.114's plan grid)
        if self.memory is not None and self.lesion != "memory_off" and touching is not None:
            p_drop, g_held, g_sd, known = self.memory.recall(self.kind)            # the grip before the lift
            trust = self._trust()
            use = known & touching & (trust > 0.5)
            floor[use] = np.maximum(floor[use], g_held[use] + self.grip_margin)
        fl = torch.as_tensor(floor, device=self.dev)
        z = self.z()
        jumping = self.jump_t > 0
        bt = None if body is None else M._T(body, self.dev)
        targets = torch.zeros(self.E, 9, device=self.dev); err = torch.zeros(self.E, device=self.dev)
        self.think[:] = 0
        for k, (N, iters, elite) in enumerate(THINK):
            idx = np.nonzero((self.acts[:, 0] == k) & (True if only is None else only))[0]
            if not len(idx):
                continue
            it = torch.as_tensor(idx, device=self.dev)
            tg, er, bp, un = self.imag.plan_subset(it, s0, gp, gq, z, risk, self.aim, jumping, N, iters, elite, fl,
                                                    bt)
            self.unsettled[idx] = un.float().cpu().numpy()
            targets[it], err[it] = tg, er
            self.last_p[it] = bp[:, 0]
            self.think[idx] = N * iters * self.imag.H * (self.imag.k_plan or self.m.k) / THINK_REF
        self.expect = err
        self.call = (self.acts[:, 4] == 1) & self.decided                         # one call per decision: one bit
        out = targets.cpu().numpy().astype(np.float32)
        if self.slip_reflex and (self.grip_extra > 0).any():                     # beneath the plan: the slip reflex
            on = (self.grip_extra > 0) & (True if only is None else np.asarray(only, bool))
            out[on] = slip_squeeze(out[on], np.asarray(O, np.float32)[on], self.grip_extra[on])
        return out

    def _trust(self):
        """Memory trusted unless emotion signals a change (q > 0.5); link_off: the fixed prior hazard."""
        if self.doubt is None or self.lesion == "link_off" or self.h is None:
            return np.ones(self.E, np.float32)
        with torch.no_grad():
            q = self.doubt(torch.cat([self.h, self.z_used()], -1)).cpu().numpy()
        return (1 - q).astype(np.float32)

    def hazard(self):
        if self.doubt is None or self.lesion == "link_off" or self.h is None:
            return np.full(self.E, 0.05, np.float32)
        with torch.no_grad():
            return self.doubt(torch.cat([self.h, self.z_used()], -1)).cpu().numpy()

    def observe(self, O, A, O2, felt=None, sense=None, parent_msg=None, mem_key=None):
        """felt: the Body's step output (energy, wear, D ...) plus e and w now; sense: the simulator's senses; mem_key
        (E, dk): the felt situation for memory. Updates feel, memory and the affect state; returns the affect input."""
        s, a, s2 = M._T(dyn_state(O), self.dev), M._T(A, self.dev), M._T(dyn_state(O2), self.dev)
        with torch.no_grad():                                                    # (feel below needs gradients)
            zz = self.z()[None]
            _, _, (mb, lb, yb), (mw, lw, yw) = self.m.nll(s[None], a[None], s2[None], zz, reduce=False)
            sur = []
            for mu, lv, y in ((mb, lb, yb), (mw, lw, yw)):                        # error beyond the model's own
                var = lv.exp().mean(0) + mu.var(0)
                sur.append(torch.log((((mu.mean(0) - y[0]) ** 2) / var).mean(-1) + 1e-6))
        self.sur_b, self.sur_w = sur[0].cpu().numpy(), sur[1].cpu().numpy()
        if self.slip_reflex and sense is not None:
            self.grip_extra, slipped = slip_update(np.asarray(O), np.asarray(O2), sense["tip_force_cube"], self.grip_extra)
            self.slips += int(slipped.sum())
        if self.feel_on:
            self.feel.observe(s, a, s2)
            self.feel.update(torch.as_tensor(np.asarray(PLAST)[self.acts[:, 2]], device=self.dev, dtype=torch.float32))
        if self.approach_first and not self._approached:
            self._approached = True
            self.jump(torch.arange(self.E, device=self.dev), s2, M._T(O2[:, GPOS], self.dev)); self.log["jumps"] -= self.E
        self.jump_t = (self.jump_t - 1).clamp_min(0)
        gp2, gq2 = M._T(O2[:, GPOS], self.dev), M._T(O2[:, GQ], self.dev)
        with torch.no_grad():
            g = ((s2[:, D_CPOS] - gp2).norm(dim=-1) + 0.02 * M.sym_angle(s2[:, D_CQ], gq2, self.imag.sym)).cpu().numpy()
        progress = g - (self.expect.cpu().numpy() if torch.is_tensor(self.expect) else 0)
        mem = self._memory_step(O, O2, sense, felt, mem_key)
        x = self._affect_input(felt, sense, progress, mem, parent_msg)
        if self.affect is not None:
            with torch.no_grad():
                self.h, self.zs, self.zv = self.affect.cell(M._T(x, self.dev), self.h, self.zs)
                self.z_sum = self.zv.sum(0) + (self.z_sum if hasattr(self, "z_sum") else 0); self.z_n = \
                    getattr(self, "z_n", 0) + len(self.zv)                         # the average feeling, for lesions
        self.x_last = x
        return x

    def _memory_step(self, O, O2, sense, felt, key):
        """Touch events for memory: a touch starts with the cube held by two or more fingers; it ends when they let go.
        Its outcome is resolved 5 steps later: dropped (fell 1 cm or more, not at the goal), held (lifted 2 cm or kept
        at the goal)."""
        E = self.E; out = np.zeros((E, 4), np.float32); self.mem_om *= 0.9; self.dropped_now = np.zeros(E, bool)
        self.n_obs += 1
        if self.memory is None or self.lesion == "memory_off" or sense is None or key is None:
            return out
        cube_f = sense["tip_force_cube"] > 0.2
        grasp = cube_f.sum(1) >= 2
        bottom = O2[:, CPOS][:, 2] - O2[:, CSIZE][:, 0] / 2
        new = grasp & (self.touch_t < 0)
        if new.any():
            self.kind[new] = self.memory.kind_of(key[new])
            hz = np.concatenate([self.h.cpu().numpy(), self.zv.cpu().numpy()], 1) if self.h is not None else None
            for i in np.nonzero(new)[0]:
                self.touch_t[i] = 0; self.touch_grip[i] = []; self.lifted[i] = False; self.touch_guided[i] = False
                self.touch_hz[i] = None if hz is None else hz[i]
        on = self.touch_t >= 0
        for i in np.nonzero(on)[0]:
            self.touch_t[i] += 1; self.touch_guided[i] |= bool(self.guided_now[i])
            if self.imag.grip:
                self.touch_grip[i].append(float(self.last_p[i, 4]))                 # the grip actually commanded
            self.lifted[i] |= bottom[i] > 0.02
        ended = on & ~grasp
        hzd = self.hazard()
        for i in np.nonzero(ended)[0]:
            self.pending[i] = (5, float(bottom[i]), self.kind[i], float(np.median(self.touch_grip[i])) if self.touch_grip[i]
                               else 0.0, bool(self.lifted[i]), self.touch_hz[i], float(hzd[i]), bool(self.touch_guided[i]),
                               self.n_obs)
            self.touch_t[i] = -1
        done = []
        for i, (n, b0, k, gu, lifted, hz0, hz_now, gd, t_end) in self.pending.items():
            if n > 1:
                self.pending[i] = (n - 1, b0, k, gu, lifted, hz0, hz_now, gd, t_end); continue
            gp = O2[i, GPOS]; at_goal = np.linalg.norm(O2[i, CPOS] - gp) < O2[i, CSIZE][0] / 2
            dropped = (b0 - bottom[i] > 0.01) and not at_goal
            held = (lifted and not dropped) or at_goal
            if dropped:
                self.dropped_now[i] = True                                         # a drop is felt either way
                self.drop_lag[i] = self.n_obs - t_end                              # it happened when the touch ended
            done.append(i)
            if gd:                      # a guiding hand held it: the grip it remembers would be its own plan's, never
                continue                # executed. So nothing about grips is learned (OBS 5.126: memory hurt picking)
            sal = 0.0 if felt is None else float(min(1.0, abs(felt["de"][i]) * 50 + 0.2 * abs(self.sur_w[i])))
            om = self.memory.write(k, gu, dropped, held, salience=sal, hazard=hz_now)
            self.mem_om[i] = om
            if hz0 is not None:
                self.doubt_data.append((hz0, float(om > 0.5)))
        for i in done:
            del self.pending[i]
        p_drop, g_held, _, known = self.memory.recall(self.kind)
        out[:, 0], out[:, 1] = p_drop, g_held * 100; out[:, 2] = self.mem_om; out[:, 3] = known
        return out

    def _affect_input(self, felt, sense, progress, mem, parent_msg):
        E = self.E; x = np.zeros((E, NX), np.float32); o = 0
        if felt is not None:
            x[:, o] = felt["e"]; x[:, o + 1:o + 4] = felt["w"]
        o += 4
        if sense is not None:
            x[:, o:o + 3] = sense["tip_force"] / 2.0; x[:, o + 3:o + 6] = sense["tip_force_cube"] / 2.0
        o += 6
        if felt is not None:
            x[:, o] = felt["de"] * 100
        o += 1
        x[:, o], x[:, o + 1] = self.sur_b, self.sur_w; o += 2
        x[:, o] = np.clip(progress * 10, -5, 5); o += 1
        assert o == X_UNSETTLED
        x[:, o] = np.clip(self.unsettled * 10, 0, 5); o += 1                       # the plan is still settling
        x[:, o:o + 4] = mem; o += 4
        x[:, o:o + NM] = acts_onehot(self.acts); o += NM
        x[:, o] = 0 if parent_msg is None else parent_msg; o += 1
        x[:, o] = self.present; o += 1                                            # someone is there (OBS 5.124)
        x[:, o] = self.age / LIFE; o += 1                                         # (age stays last)
        assert o == NX
        return x


# ------------------------------------------------------------------ the parent of the next generation
class Parent:
    """A grown MU raising the next generation (math/17 §4). It watches each child's scene as if it were its own, with its
    own world model, felt context, memory and emotion, and its own body, sated and whole (it never feels the child's):
      - social referencing: when the child calls (looks to it), its forecast of its own drive 10 steps ahead in that
        scene reaches the child as one number, held for one decision period;
      - guide: when it guides, its own hand plans for that child, with the mental acts its emotion
        chooses.
    Watching, it sees what the child's hand visibly does: the grip it commands, the progress it is heading for, and how
    unsettled its movement still is (its plan's unsettledness, OBS 5.126). Nothing
    is copied into the child; the child is born fresh."""

    def __init__(self, mind: Mind4, body_p: BodyParams, look=10, scale=10.0):
        self.mind, self.look, self.scale = mind, look, scale
        E = mind.E; self.E = E
        self.body = Body(E, body_p, invulnerable=True); self.body.standard()
        self.felt = dict(e=self.body.e.copy(), w=self.body.w.copy(), de=np.full(E, -body_p.delta0, np.float32))
        self.left = np.zeros(E, int); self.guided = np.zeros(E, bool); self.k10 = HORIZONS.index(10)
        self.acts0 = torch.as_tensor(np.tile(DEFAULT_ACTS, (E, 1)), device=mind.dev)
        mind.age = np.full(E, float(LIFE), np.float32)

    def guide(self, O, mask, touching=None):
        """Fingertip targets (E, 9) from the parent's own planning; meaningful for the robots in mask."""
        self.guided = np.asarray(mask, bool).copy()
        return self.mind.act(O, body=self.body.state(), age=np.full(self.E, float(LIFE), np.float32), touching=touching,
                             only=self.guided)

    def watch(self, O, A, O2, sense, key, child):
        """Update the parent's view of every child's scene; returns its forecast of D 10 steps ahead (E,)."""
        m = self.mind
        lp = child.last_p.clone()
        lp[torch.as_tensor(self.guided, device=m.dev)] = m.last_p[torch.as_tensor(self.guided, device=m.dev)]
        m.last_p = lp; m.expect = child.expect                                    # the child's visible hand,
        un = child.unsettled.copy(); un[self.guided] = m.unsettled[self.guided]; m.unsettled = un   # and hesitation
        m.observe(O, A, O2, felt=self.felt, sense=sense, mem_key=key)
        self.guided[:] = False
        with torch.no_grad():
            d = m.affect.predict(m.zv, self.acts0, c=m.context()).mean(0)[:, self.k10]
        return d.cpu().numpy().astype(np.float32)

    def message(self, d10, call):
        """What the child hears: while it is looking (a call opens a look), 1 + scale x the parent's forecast, so an
        answer is never mistaken for silence (0)."""
        self.left[np.asarray(call, bool)] = self.look
        msg = np.where(self.left > 0, 1.0 + self.scale * np.clip(d10, 0.0, 1.0), 0.0).astype(np.float32)
        self.left = np.maximum(self.left - 1, 0)
        return msg
