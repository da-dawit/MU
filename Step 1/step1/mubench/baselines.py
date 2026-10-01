"""Reinforcement-learning baselines for MU-Bench (math/16 §4). Both are TRAINED on many development objects with gradient
descent and then FROZEN for the test streams — the standard protocol. MU-2 trains nothing; it only lives the same streams.

  PGBandit — a policy network: appearance -> grip force (categorical over FORCES), REINFORCE with a running baseline.
             The usual "RL over skill parameters" baseline; it cannot use what an attempt felt like.
  RL2      — recurrent meta-RL (Duan et al. 2016; Wang et al. 2016): a GRU sees the appearance and, after each attempt,
             what was done and what it felt like (held / slipped / broke, still weight), and chooses the next action from
             {heft, 7 forces}. Trained across thousands of objects it can LEARN to heft when hefting pays. The strongest
             fair competitor: adaptation within an object without gradient steps at test time.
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
        a = int(torch.multinomial(p, 1, generator=self.gen))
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
        a = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=self.gen))
        if self.train_mode:
            self.logps.append(torch.log_softmax(logits, -1)[a])
        self._a = a
        return ("probe", None) if a == 0 else ("grasp", float(FORCES[a - 1]))

    def observe(self, kind, F, felt):
        out = outcome(felt) if kind == "grasp" else ("broke" if felt["broke"] else ("held" if felt["lifted"] >= 0.5 else "slip"))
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
