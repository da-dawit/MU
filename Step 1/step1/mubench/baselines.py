"""Reinforcement-learning baselines for MU-Bench (math/16 §4). Both are TRAINED on many development objects with gradient
descent and then FROZEN for the test streams — the standard protocol. MU-2 trains nothing; it only lives the same streams.

  PGBandit — a policy network: appearance -> grip force (categorical over FORCES), REINFORCE with a running baseline.
             The usual "RL over skill parameters" baseline; it cannot use what an attempt felt like.
  RL2      — recurrent meta-RL (Duan et al. 2016; Wang et al. 2016): a GRU sees the appearance and, after each attempt,
             what was done and what it felt like (held / slipped / broke, still weight), and chooses the next action from
             {heft, 7 forces}. Trained across thousands of objects it can LEARN to heft when hefting pays. Adaptation within
             an object without gradient steps at test time.
  VariBAD  — Bayes-adaptive deep RL by meta-learning (Zintgraf et al., ICLR 2020): an explicit BELIEF about the hidden
             object (a Gaussian over a latent vector, updated by a recurrent encoder after every attempt), a decoder trained
             to predict from that belief what every action would lead to, and a policy acting on the belief's mean and
             variance — so it can learn when information is worth gathering. The meta-RL counterpart of MU's posterior
             over kinds (OBS 5.54).
Episode = one object, up to K attempts; return = 1 if held, minus a small cost per attempt (and per heft).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .mu2 import FORCES, PROBE, outcome

APP_DIM = 8
ATTEMPT_COST, HEFT_COST = 0.05, 0.03


class PGBandit:
    def __init__(self, hidden: int = 64, lr: float = 3e-3, seed: int = 0):
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(APP_DIM, hidden), nn.Tanh(), nn.Linear(hidden, len(FORCES)))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gen = torch.Generator().manual_seed(seed); self.base = 0.0; self.train_mode = False

    def start_object(self, app):
        self.app = torch.as_tensor(app, dtype=torch.float32); self.logps = []

    def choose(self):
        logits = self.net(self.app)
        p = torch.softmax(logits, -1)
        a = int(torch.argmax(p)) if (getattr(self, "greedy", False) and not self.train_mode) else int(torch.multinomial(p, 1, generator=self.gen))
        if self.train_mode:
            self.logps.append(torch.log_softmax(logits, -1)[a])
        return "grasp", float(FORCES[a])

    def observe(self, kind, F, felt):
        return outcome(felt)

    def end_object(self, success: int, attempts: int, hefts: int):
        if not self.train_mode or not self.logps:
            return
        R = success - ATTEMPT_COST * attempts
        loss = -(R - self.base) * torch.stack(self.logps).sum()
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.base = 0.95 * self.base + 0.05 * R


class RL2:
    N_ACT = 1 + len(FORCES)                      # 0 = heft, 1.. = forces
    IN = APP_DIM + 1 + N_ACT + 3 + 1             # appearance, first-step flag, last action, last outcome, last still weight

    def __init__(self, hidden: int = 64, lr: float = 2e-3, seed: int = 0):
        torch.manual_seed(seed)
        self.gru = nn.GRUCell(self.IN, hidden); self.head = nn.Linear(hidden, self.N_ACT)
        self.opt = torch.optim.Adam(list(self.gru.parameters()) + list(self.head.parameters()), lr=lr)
        self.gen = torch.Generator().manual_seed(seed); self.base = 0.0; self.train_mode = False
        self.hidden = hidden

    def start_object(self, app):
        self.app = torch.as_tensor(app, dtype=torch.float32)
        self.h = torch.zeros(1, self.hidden); self.prev = None; self.logps = []

    def _x(self):
        x = torch.zeros(self.IN)
        x[:APP_DIM] = self.app
        if self.prev is None:
            x[APP_DIM] = 1.0
        else:
            a, out, heft = self.prev
            x[APP_DIM + 1 + a] = 1.0
            x[APP_DIM + 1 + self.N_ACT + {"held": 0, "slip": 1, "broke": 2}[out]] = 1.0
            x[-1] = heft
        return x.unsqueeze(0)

    def choose(self):
        self.h = self.gru(self._x(), self.h)
        logits = self.head(self.h)[0]
        a = int(torch.argmax(logits)) if (getattr(self, "greedy", False) and not self.train_mode) else \
            int(torch.multinomial(torch.softmax(logits, -1), 1, generator=self.gen))
        if self.train_mode:
            self.logps.append(torch.log_softmax(logits, -1)[a])
        self._a = a
        return ("probe", None) if a == 0 else ("grasp", float(FORCES[a - 1]))

    def observe(self, kind, F, felt):
        out = outcome(felt) if kind == "grasp" else ("broke" if felt["broke"] else
                                                     ("held" if felt.get("airborne", felt["lifted"] >= 0.5) else "slip"))
        self.prev = (self._a, out, float(felt["heft"]))
        if not self.train_mode:
            self.h = self.h.detach()
        return out

    def end_object(self, success: int, attempts: int, hefts: int):
        if not self.train_mode or not self.logps:
            return
        R = success - ATTEMPT_COST * attempts - HEFT_COST * hefts
        loss = -(R - self.base) * torch.stack(self.logps).sum()
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.base = 0.95 * self.base + 0.05 * R
        self.h = self.h.detach()


class VariBAD:
    """VariBAD for MU-Bench (Zintgraf et al. 2020), with RL²'s inputs, actions, objective and training budget.
    Encoder: a GRU over (appearance, first-step flag, last action, last outcome, last still weight) -> belief q_t(m) =
    N(mu_t, diag sigma_t^2) over a latent object vector m. Decoder: from m (and the appearance), the outcome of EVERY
    action (held / slipped / broke; for the heft, lifted / not). ELBO per object, VariBAD-style: from every belief
    q_t, reconstruct the whole object's observed outcomes, with KL(q_t || q_{t-1}) (q_0 = N(0, I)). Policy: on
    (appearance, mu_t, log sigma_t^2), REINFORCE with a running baseline on the return R = success - 0.05 attempts -
    0.03 hefts; the policy gradient does not flow into the encoder (as in VariBAD)."""
    N_ACT = 1 + len(FORCES)
    IN = APP_DIM + 1 + N_ACT + 3 + 1

    def __init__(self, latent: int = 5, hidden: int = 64, lr: float = 2e-3, kl_w: float = 0.1, seed: int = 0):
        torch.manual_seed(seed)
        self.enc = nn.GRUCell(self.IN, hidden)
        self.mu, self.lv = nn.Linear(hidden, latent), nn.Linear(hidden, latent)
        self.dec = nn.Sequential(nn.Linear(latent + APP_DIM, hidden), nn.Tanh(), nn.Linear(hidden, self.N_ACT * 3))
        self.pi = nn.Sequential(nn.Linear(APP_DIM + 2 * latent, hidden), nn.Tanh(), nn.Linear(hidden, self.N_ACT))
        vae = list(self.enc.parameters()) + list(self.mu.parameters()) + list(self.lv.parameters()) + list(self.dec.parameters())
        self.opt_vae = torch.optim.Adam(vae, lr=lr); self.opt_pi = torch.optim.Adam(self.pi.parameters(), lr=lr)
        self.gen = torch.Generator().manual_seed(seed); self.base = 0.0; self.train_mode = False
        self.hidden, self.latent, self.kl_w = hidden, latent, kl_w

    def start_object(self, app):
        self.app = torch.as_tensor(app, dtype=torch.float32)
        self.h = torch.zeros(1, self.hidden); self.prev = None; self.logps = []; self.beliefs = []; self.pairs = []

    def _x(self):
        x = torch.zeros(self.IN)
        x[:APP_DIM] = self.app
        if self.prev is None:
            x[APP_DIM] = 1.0
        else:
            a, out, heft = self.prev
            x[APP_DIM + 1 + a] = 1.0
            x[APP_DIM + 1 + self.N_ACT + {"held": 0, "slip": 1, "broke": 2}[out]] = 1.0
            x[-1] = heft
        return x.unsqueeze(0)

    def _belief(self):
        self.h = self.enc(self._x(), self.h)
        mu, lv = self.mu(self.h)[0], self.lv(self.h)[0].clamp(-8, 4)
        self.beliefs.append((mu, lv))
        return mu, lv

    def choose(self):
        mu, lv = self._belief()
        logits = self.pi(torch.cat([self.app, mu.detach(), lv.detach()]))
        a = int(torch.argmax(logits)) if (getattr(self, "greedy", False) and not self.train_mode) else \
            int(torch.multinomial(torch.softmax(logits, -1), 1, generator=self.gen))
        if self.train_mode:
            self.logps.append(torch.log_softmax(logits, -1)[a])
        self._a = a
        return ("probe", None) if a == 0 else ("grasp", float(FORCES[a - 1]))

    def observe(self, kind, F, felt):
        out = outcome(felt) if kind == "grasp" else ("broke" if felt["broke"] else
                                                     ("held" if felt.get("airborne", felt["lifted"] >= 0.5) else "slip"))
        self.prev = (self._a, out, float(felt["heft"]))
        self.pairs.append((self._a, {"held": 0, "slip": 1, "broke": 2}[out]))
        if not self.train_mode:
            self.h = self.h.detach()
        return out

    def end_object(self, success: int, attempts: int, hefts: int):
        if not self.train_mode:
            return
        if self.prev is not None:
            self._belief()                                   # the belief after the last outcome, too
        if self.pairs:
            acts = torch.tensor([a for a, _ in self.pairs]); outs = torch.tensor([o for _, o in self.pairs])
            nll, kl, prev = 0.0, 0.0, (torch.zeros(self.latent), torch.zeros(self.latent))
            for mu, lv in self.beliefs:
                m = mu + torch.exp(0.5 * lv) * torch.randn(self.latent, generator=self.gen)
                logits = self.dec(torch.cat([m, self.app])).view(self.N_ACT, 3)
                nll = nll + nn.functional.cross_entropy(logits[acts], outs, reduction="sum")
                pm, plv = prev
                kl = kl + 0.5 * torch.sum(plv - lv + (torch.exp(lv) + (mu - pm) ** 2) / torch.exp(plv) - 1)
                prev = (mu.detach(), lv.detach())
            loss = (nll + self.kl_w * kl) / len(self.beliefs)
            self.opt_vae.zero_grad(); loss.backward(); self.opt_vae.step()
        if self.logps:
            R = success - ATTEMPT_COST * attempts - HEFT_COST * hefts
            pl = -(R - self.base) * torch.stack(self.logps).sum()
            self.opt_pi.zero_grad(); pl.backward(); self.opt_pi.step()
            self.base = 0.95 * self.base + 0.05 * R
        self.h = self.h.detach()


def _step_reward(kind, out):
    """The RL objective spread over steps: -0.05 per grasp attempt, -0.03 per heft, +1 when the object is held."""
    return (-HEFT_COST if kind == "probe" else -ATTEMPT_COST) + (1.0 if (kind == "grasp" and out == "held") else 0.0)


class PPO:
    """Vanilla PPO (Schulman et al. 2017) on MU-Bench: an MLP actor-critic on the CURRENT step's observation only —
    appearance, attempts used, whether it has hefted, the last action, its outcome and still weight. No recurrence and no
    belief: the standard deep-RL agent. Actions {heft, 7 forces}. Per-step reward = the RL objective spread over steps.
    Update every `n_obj` objects: GAE (gamma 1, lambda 0.95), clip 0.2, 4 epochs, minibatch 64, entropy 0.01, Adam 3e-4.
    Trained on the same objects as RL² and VariBAD, then frozen; frozen, it acts greedily."""
    N_ACT = 1 + len(FORCES)
    OBS = APP_DIM + 2 + N_ACT + 3 + 1

    def __init__(self, hidden: int = 64, lr: float = 3e-4, n_obj: int = 32, epochs: int = 4, mb: int = 64,
                 clip: float = 0.2, ent: float = 0.01, lam: float = 0.95, K: int = 4, seed: int = 0):
        torch.manual_seed(seed)
        self.pi = nn.Sequential(nn.Linear(self.OBS, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, self.N_ACT))
        self.v = nn.Sequential(nn.Linear(self.OBS, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.opt = torch.optim.Adam(list(self.pi.parameters()) + list(self.v.parameters()), lr=lr)
        self.gen = torch.Generator().manual_seed(seed); self.train_mode = False
        self.n_obj, self.epochs, self.mb, self.clip, self.ent, self.lam, self.K = n_obj, epochs, mb, clip, ent, lam, K
        self.buf = []                                            # finished episodes: lists of (obs, a, logp, v, r)

    def start_object(self, app):
        self.app = torch.as_tensor(app, dtype=torch.float32); self.used = 0; self.hefted = 0; self.prev = None; self.ep = []

    def _obs(self):
        x = torch.zeros(self.OBS)
        x[:APP_DIM] = self.app; x[APP_DIM] = self.used / self.K; x[APP_DIM + 1] = float(self.hefted)
        if self.prev is not None:
            a, out, heft = self.prev
            x[APP_DIM + 2 + a] = 1.0
            x[APP_DIM + 2 + self.N_ACT + {"held": 0, "slip": 1, "broke": 2}[out]] = 1.0
            x[-1] = heft
        return x

    def choose(self):
        o = self._obs()
        with torch.no_grad():
            logits = self.pi(o); v = float(self.v(o))
        if self.train_mode:
            a = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=self.gen))
        else:
            a = int(torch.argmax(logits))
        self.ep.append([o, a, float(torch.log_softmax(logits, -1)[a]), v, 0.0])
        self._a = a
        return ("probe", None) if a == 0 else ("grasp", float(FORCES[a - 1]))

    def observe(self, kind, F, felt):
        out = outcome(felt) if kind == "grasp" else ("broke" if felt["broke"] else
                                                     ("held" if felt.get("airborne", felt["lifted"] >= 0.5) else "slip"))
        self.ep[-1][4] = _step_reward(kind, out)
        self.prev = (self._a, out, float(felt["heft"]))
        if kind == "probe":
            self.hefted = 1
        else:
            self.used += 1
        return out

    def end_object(self, success: int, attempts: int, hefts: int):
        if not self.train_mode or not self.ep:
            return
        self.buf.append(self.ep)
        if len(self.buf) >= self.n_obj:
            self._update(); self.buf = []

    def _update(self):
        O, A, LP, ADV, RET = [], [], [], [], []
        for ep in self.buf:
            vals = [s[3] for s in ep] + [0.0]; gae = 0.0; advs = []
            for t in reversed(range(len(ep))):
                delta = ep[t][4] + vals[t + 1] - vals[t]
                gae = delta + self.lam * gae; advs.insert(0, gae)
            for t, s in enumerate(ep):
                O.append(s[0]); A.append(s[1]); LP.append(s[2]); ADV.append(advs[t]); RET.append(advs[t] + s[3])
        O = torch.stack(O); A = torch.tensor(A); LP = torch.tensor(LP); ADV = torch.tensor(ADV); RET = torch.tensor(RET)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        n = len(A)
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=self.gen)
            for i in range(0, n, self.mb):
                idx = perm[i:i + self.mb]
                logits = self.pi(O[idx]); lp = torch.log_softmax(logits, -1).gather(1, A[idx, None])[:, 0]
                ratio = torch.exp(lp - LP[idx])
                pl = -torch.min(ratio * ADV[idx], torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * ADV[idx]).mean()
                vl = ((self.v(O[idx])[:, 0] - RET[idx]) ** 2).mean()
                ent = -(torch.softmax(logits, -1) * torch.log_softmax(logits, -1)).sum(-1).mean()
                loss = pl + 0.5 * vl - self.ent * ent
                self.opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(list(self.pi.parameters()) + list(self.v.parameters()), 0.5); self.opt.step()


class TD3:
    """TD3 (Fujimoto, van Hoof & Meger 2018) on MU-Bench with a CONTINUOUS grip force — 3 to 30 N on a log scale, finer
    than MU's 7 levels — and a heft gate: the actor outputs (force, gate); gate > 0 hefts first (once per object).
    MLP actor and twin critics on the current step's observation (as PPO). Replay 100k, batch 64, policy delay 2, target
    noise 0.2 (clip 0.5), exploration noise 0.1, tau 0.005, gamma 0.99, Adam 3e-4, 200 random warm-up steps, one update
    per step. Trained on the same objects, then frozen (deterministic actor)."""
    OBS = APP_DIM + 4 + 3 + 1                    # appearance, attempts/K, hefted, first flag, last log-force, outcome, weight

    def __init__(self, hidden: int = 64, lr: float = 3e-4, K: int = 4, seed: int = 0, buffer: int = 100_000,
                 batch: int = 64, gamma: float = 0.99, tau: float = 0.005, noise: float = 0.1, tnoise: float = 0.2,
                 tclip: float = 0.5, delay: int = 2, warmup: int = 200):
        torch.manual_seed(seed)
        mlp = lambda i, o, out=None: nn.Sequential(nn.Linear(i, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                                   nn.Linear(hidden, o), *( [out] if out else []))
        self.actor, self.actor_t = mlp(self.OBS, 2, nn.Tanh()), mlp(self.OBS, 2, nn.Tanh())
        self.q1, self.q2, self.q1_t, self.q2_t = (mlp(self.OBS + 2, 1) for _ in range(4))
        for t, s in ((self.actor_t, self.actor), (self.q1_t, self.q1), (self.q2_t, self.q2)):
            t.load_state_dict(s.state_dict())
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.gen = torch.Generator().manual_seed(seed); self.rng = np.random.default_rng(seed); self.train_mode = False
        self.K, self.cap, self.batch, self.gamma, self.tau = K, buffer, batch, gamma, tau
        self.noise, self.tnoise, self.tclip, self.delay, self.warmup = noise, tnoise, tclip, delay, warmup
        self.S, self.Aa, self.R, self.S2, self.D = [], [], [], [], []
        self.steps = 0; self.updates = 0; self.pending = None

    @staticmethod
    def force_of(a0):
        return float(3.0 * 10 ** ((a0 + 1.0) / 2.0))           # [-1, 1] -> 3..30 N, log scale

    def start_object(self, app):
        self.app = torch.as_tensor(app, dtype=torch.float32); self.used = 0; self.hefted = 0; self.prev = None

    def _obs(self):
        x = torch.zeros(self.OBS)
        x[:APP_DIM] = self.app; x[APP_DIM] = self.used / self.K; x[APP_DIM + 1] = float(self.hefted)
        if self.prev is None:
            x[APP_DIM + 2] = 1.0
        else:
            F, out, heft = self.prev
            x[APP_DIM + 3] = 0.0 if F is None else float(np.log10(F / 3.0) * 2 - 1)
            x[APP_DIM + 4 + {"held": 0, "slip": 1, "broke": 2}[out]] = 1.0
            x[-1] = heft
        return x

    def _push(self, s2, done):
        s, a, r = self.pending
        if len(self.S) >= self.cap:
            for L in (self.S, self.Aa, self.R, self.S2, self.D):
                L.pop(0)
        self.S.append(s); self.Aa.append(a); self.R.append(r); self.S2.append(s2); self.D.append(float(done))
        self.pending = None
        if self.train_mode and len(self.S) >= max(self.batch, self.warmup):
            self._update()

    def choose(self):
        s = self._obs()
        if self.pending is not None:
            self._push(s, False)
        if self.train_mode and self.steps < self.warmup:
            a = torch.as_tensor(self.rng.uniform(-1, 1, 2), dtype=torch.float32)
        else:
            with torch.no_grad():
                a = self.actor(s)
            if self.train_mode:
                a = (a + self.noise * torch.randn(2, generator=self.gen)).clamp(-1, 1)
        self.steps += self.train_mode
        self._s, self._act = s, a
        if a[1] > 0 and not self.hefted:
            self._kind = "probe"; return "probe", None
        self._kind = "grasp"; return "grasp", self.force_of(float(a[0]))

    def observe(self, kind, F, felt):
        out = outcome(felt) if kind == "grasp" else ("broke" if felt["broke"] else
                                                     ("held" if felt.get("airborne", felt["lifted"] >= 0.5) else "slip"))
        self.pending = (self._s, self._act, _step_reward(kind, out))
        self.prev = (F, out, float(felt["heft"]))
        if kind == "probe":
            self.hefted = 1
        else:
            self.used += 1
        return out

    def end_object(self, success: int, attempts: int, hefts: int):
        if self.pending is not None:
            if self.train_mode:
                self._push(torch.zeros(self.OBS), True)
            self.pending = None

    def _update(self):
        idx = self.rng.integers(0, len(self.S), self.batch)
        s = torch.stack([self.S[i] for i in idx]); a = torch.stack([self.Aa[i] for i in idx])
        r = torch.tensor([self.R[i] for i in idx]); s2 = torch.stack([self.S2[i] for i in idx]); d = torch.tensor([self.D[i] for i in idx])
        with torch.no_grad():
            n = (self.tnoise * torch.randn(a.shape, generator=self.gen)).clamp(-self.tclip, self.tclip)
            a2 = (self.actor_t(s2) + n).clamp(-1, 1)
            q_t = torch.min(self.q1_t(torch.cat([s2, a2], 1)), self.q2_t(torch.cat([s2, a2], 1)))[:, 0]
            y = r + self.gamma * (1 - d) * q_t
        sa = torch.cat([s, a], 1)
        lq = ((self.q1(sa)[:, 0] - y) ** 2).mean() + ((self.q2(sa)[:, 0] - y) ** 2).mean()
        self.opt_q.zero_grad(); lq.backward(); self.opt_q.step()
        self.updates += 1
        if self.updates % self.delay == 0:
            la = -self.q1(torch.cat([s, self.actor(s)], 1)).mean()
            self.opt_a.zero_grad(); la.backward(); self.opt_a.step()
            with torch.no_grad():
                for t, src in ((self.actor_t, self.actor), (self.q1_t, self.q1), (self.q2_t, self.q2)):
                    for pt, ps in zip(t.parameters(), src.parameters()):
                        pt.mul_(1 - self.tau).add_(self.tau * ps)


class MFEC:
    """Model-Free Episodic Control (Blundell et al. 2016, "Model-Free Episodic Control", arXiv:1606.04460) on MU-Bench: the
    standard EPISODIC-MEMORY baseline, the closest prior method to MU's case memory. One table per action of (observation,
    best return seen after taking that action there). Q(o, a) = the stored value if o was met exactly, else the mean of the
    k = 11 nearest stored observations' values (Euclidean on the raw observation, which is low-dimensional here, so no
    random projection is needed). After each object, every (o, a) of the episode is written with its return, keeping the
    max where o was met before (the paper's update). epsilon-greedy while training (epsilon 0.1); untried actions first;
    frozen, it acts greedily and writes nothing. Observation and reward exactly as our PPO's (the current step only)."""
    N_ACT = 1 + len(FORCES)
    OBS = APP_DIM + 2 + N_ACT + 3 + 1

    def __init__(self, k: int = 11, eps: float = 0.1, K: int = 4, seed: int = 0):
        self.k, self.eps, self.K = k, eps, K
        self.rng = np.random.default_rng(seed); self.train_mode = False; self.greedy = False
        self.keys = [np.zeros((0, self.OBS)) for _ in range(self.N_ACT)]
        self.vals = [np.zeros(0) for _ in range(self.N_ACT)]

    def start_object(self, app):
        self.app = np.asarray(app, float); self.used = 0; self.hefted = 0; self.prev = None; self.ep = []

    def _obs(self):
        x = np.zeros(self.OBS)
        x[:APP_DIM] = self.app; x[APP_DIM] = self.used / self.K; x[APP_DIM + 1] = float(self.hefted)
        if self.prev is not None:
            a, out, heft = self.prev
            x[APP_DIM + 2 + a] = 1.0
            x[APP_DIM + 2 + self.N_ACT + {"held": 0, "slip": 1, "broke": 2}[out]] = 1.0
            x[-1] = heft
        return x

    def _q(self, o):
        q = np.full(self.N_ACT, np.inf)                           # an untried action is tried first
        for a in range(self.N_ACT):
            K_, V_ = self.keys[a], self.vals[a]
            if len(V_) == 0:
                continue
            d = ((K_ - o) ** 2).sum(1); j = int(np.argmin(d))
            if d[j] < 1e-12:
                q[a] = V_[j]
            else:
                nn_ = np.argpartition(d, self.k - 1)[: self.k] if len(d) > self.k else np.arange(len(d))
                q[a] = float(V_[nn_].mean())
        return q

    def choose(self):
        o = self._obs()
        if self.train_mode and self.rng.random() < self.eps:
            a = int(self.rng.integers(self.N_ACT))
        else:
            q = self._q(o); a = int(self.rng.choice(np.flatnonzero(q == q.max())))
        self.ep.append([o, a, 0.0]); self._a = a
        return ("probe", None) if a == 0 else ("grasp", float(FORCES[a - 1]))

    def observe(self, kind, F, felt):
        out = outcome(felt) if kind == "grasp" else ("broke" if felt["broke"] else
                                                     ("held" if felt.get("airborne", felt["lifted"] >= 0.5) else "slip"))
        self.ep[-1][2] = _step_reward(kind, out)
        self.prev = (self._a, out, float(felt["heft"]))
        if kind == "probe":
            self.hefted = 1
        else:
            self.used += 1
        return out

    def end_object(self, success: int, attempts: int, hefts: int):
        if not self.train_mode or not self.ep:
            return
        R = 0.0
        for o, a, r in reversed(self.ep):                         # the return after each step (gamma 1)
            R += r
            K_, V_ = self.keys[a], self.vals[a]
            if len(V_):
                d = ((K_ - o) ** 2).sum(1); j = int(np.argmin(d))
                if d[j] < 1e-12:
                    V_[j] = max(V_[j], R)
                    continue
            self.keys[a] = np.vstack([K_, o[None]]); self.vals[a] = np.append(V_, R)
