"""MU-1 in the Step-1 grid (ADR-E48, math/16). No policy network, no reward function, no policy gradient.

Each step MU-1
  1. FEELS each possible move through memory: what touching what is there would do to its body (felt memory, math/14),
     or — for a thing never touched — what things that *behave* alike did (analogy, math/16 §3.2);
  2. IMAGINES short futures over its own moves and values them by what they do to the body's needs (math/16 §3.0):
     V = D(now) − D(after), D = (1 − e)² + d², death = 2. Energy is worth more when hungry; risk is accepted only when the
     need is great — nothing is weighted by hand;
  3. CHOOSES the move that feels best, acts, feels the outcome, and remembers it (Bayesian; believes a first contact,
     re-learns a change at once);
  4. lets EMOTION — need, harm, progress, alarm, mood — set how far to trust memory (a felt memory of how often things
     changed when it felt alarmed vs calm: the emotion -> memory link, gradient-free) and notice when it is STUCK;
  5. when stuck, JUMPS (math/16 §3.4): doubts all beliefs, explores, or carries on — chosen from felt memory of what each
     of its own jumps did for its body before.

Innate ("nature", math/16 §3.5): the body schema — drain per move and per rest, healing at rest, death at e = 0 or
d = 1 — and the memory rule. Learned from experience ("nurture"): what every thing does, how things behave, when things
change, which way of coping works. Probes treat MU-1 like the Step-1 children: same rollout buffers, same lesions
(memory frozen, emotion off via intervention "zero", link cut via em_lesion).
"""
from __future__ import annotations

import numpy as np
import torch

from ..config import N_PLANES, N_ACTIONS
from ..agent.grounding import Grounding, INTENT_DISP

Z_NAMES = ("need", "harm", "progress", "alarm", "mood", "stuck")
OPTIONS = ("continue", "doubt_all", "explore")          # the MU jump's meta-level choices (no parent in these worlds)


class MUMemory(Grounding):
    """The Bayesian felt memory (math/14 §2) plus MU-1's other memories, so that a probe's state()/load() restores ALL
    of what MU knows: behaviour signatures (analogy), change rates by emotional state (doubt), felt memory of jumps."""

    MU_KEYS = ("beta", "seen", "chg", "expo", "meta_n", "meta_mu")

    def reset(self):
        super().reset()
        B, dev = self.B, self.device
        self.beta = torch.zeros(B, N_PLANES, device=dev)                  # how often a thing of each kind moves (EMA)
        self.seen = torch.zeros(B, N_PLANES, device=dev)                  # 1 once a kind has been seen at all
        self.chg = torch.zeros(B, 2, N_PLANES, device=dev)                # soft count of changes found, by calm/alarmed
        self.expo = torch.zeros(B, 2, device=dev)                         # steps lived calm / alarmed
        self.meta_n = torch.zeros(B, 3, len(OPTIONS), device=dev)         # felt memory of jumps, by need level
        self.meta_mu = torch.zeros(B, 3, len(OPTIONS), device=dev)

    def state(self):
        st = super().state()
        st.update({k: getattr(self, k).clone() for k in self.MU_KEYS})
        return st

    def load(self, st):
        super().load(st)
        for k in self.MU_KEYS:
            if k in st:
                setattr(self, k, st[k].clone())


def _nb(t, dr: int, dc: int, fill: float):
    """out[..., r, c] = t[..., r + dr, c + dc] inside the grid, `fill` outside."""
    out = torch.full_like(t, fill)
    G = t.shape[-1]
    rs, re_ = max(0, -dr), G - max(0, dr)
    cs, ce = max(0, -dc), G - max(0, dc)
    out[..., rs:re_, cs:ce] = t[..., rs + dr:re_ + dr, cs + dc:ce + dc]
    return out


class MUAgent:
    def __init__(self, cfg: dict, world, seed: int, rollout_len: int, device: str = "cpu"):
        self.device = torch.device(device)
        self.B, self.G, self.T = world.B, world.G, int(rollout_len)
        self.cfg = dict(cfg)
        self.grounding = MUMemory(self.B, self.device, enabled=True, perceive="raw", map_actions=True, mem_rule="bayes",
                                  bayes_q=float(cfg.get("q0", 1e-4)))
        self.H = int(cfg.get("horizon", 15)); self.gamma = float(cfg.get("gamma", 0.95))
        self.temp = float(cfg.get("temperature", 0.002))
        self.analogy = bool(cfg.get("analogy", True)); self.sigma_beta = float(cfg.get("analogy_sigma", 0.05))
        self.thompson = bool(cfg.get("thompson", True)); self.ts_every = int(cfg.get("ts_every", 32))
        self._ts_eps, self._ts_t = None, 0
        self.em_link = bool(cfg.get("em_link", True)); self.jump_enabled = bool(cfg.get("jump", True))
        self.stuck_steps = int(cfg.get("stuck_steps", 15)); self.jump_len = int(cfg.get("jump_len", 30))
        self.stuck_need = float(cfg.get("stuck_need", 0.25))
        wc = world.cfg                                                   # the body schema (innate)
        self.drain, self.move_mult = float(wc.drain), float(wc.move_cost_mult)
        self.c_dmg, self.heal = float(wc.drain_damage_mult), float(wc.heal_per_rest_step)
        self.gen = torch.Generator(device="cpu"); self.gen.manual_seed(int(seed))
        self.intervention = None; self.em_lesion = False; self.watcher = None
        self.z = torch.zeros(self.B, len(Z_NAMES), device=self.device)
        self.obs = None; self.prev_planes = None
        self._reset_emotion(torch.ones(self.B, dtype=torch.bool, device=self.device))

    # ------------------------------------------------------------------ plumbing (same interface as ChildEmergent)
    def _reset_emotion(self, idx):
        if not hasattr(self, "progress"):
            B, dev = self.B, self.device
            self.progress = torch.zeros(B, device=dev); self.mood = torch.zeros(B, device=dev)
            self.stuck_cnt = torch.zeros(B, device=dev); self.jump_timer = torch.zeros(B, device=dev)
            self.jump_opt = torch.zeros(B, dtype=torch.long, device=dev); self.jump_D0 = torch.zeros(B, device=dev)
            self.jump_bin = torch.zeros(B, dtype=torch.long, device=dev); self.pred_v = torch.zeros(B, device=dev)
            self.d_trend = torch.zeros(B, device=dev)
        for t in (self.progress, self.stuck_cnt, self.jump_timer, self.d_trend):
            t[idx] = 0.0

    def attach(self, obs):
        self.obs = (obs[0].to(self.device), obs[1].to(self.device)); self.prev_planes = None
        self._reset_emotion(torch.ones(self.B, dtype=torch.bool, device=self.device))
        self.mood.zero_()

    def _emotion_off(self):
        return self.intervention is not None and self.intervention.get("kind") == "zero"

    # ------------------------------------------------------------------ analogy (math/16 §3.2)
    def _update_signatures(self, prev_planes, planes, valid):
        """valid (B,): an ordinary step of one life (no birth, death or truncation), so changes are movements."""
        g = self.grounding
        if g.frozen:
            return
        present = planes[:, 1:].flatten(2).sum(-1)                                   # (B, P-1) how many of each kind
        g.seen[:, 1:] = torch.maximum(g.seen[:, 1:], ((present > 0) & valid.unsqueeze(1)).float())
        prev, cur = prev_planes[:, 1:] > 0, planes[:, 1:] > 0
        off, on = prev & ~cur, cur & ~prev
        near_on = torch.zeros_like(on)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            near_on |= _nb(on.float(), dr, dc, 0.0) > 0
        moved = (off & near_on).flatten(2).sum(-1).float()                            # objects that stepped to a neighbour
        n_prev = prev.flatten(2).sum(-1).float()
        rate = moved / n_prev.clamp(min=1.0)
        upd = (n_prev > 0) & valid.unsqueeze(1)
        g.beta[:, 1:] = torch.where(upd, 0.98 * g.beta[:, 1:] + 0.02 * rate, g.beta[:, 1:])

    def _beliefs(self):
        """(B, P, K) mean and variance of what each kind is expected to do to the body. Touched kinds: memory's predictive
        distribution (doubt S mixes the belief with 'unknown'). Untouched kinds: the analogy prior — a resemblance-weighted
        mixture of touched kinds and 'anything' (weight 1, mean 0, variance v0), so one weak resemblance cannot make MU
        sure (math/16 §3.2). Without analogy: 'anything'.
        The prior's variance is the mixture's exact variance (law of total variance): the analogues' own doubt PLUS their
        disagreement with each other. If a still, never-touched kind resembles both food and fire, MU is unsure whether
        it is good or bad — not sure that it is mildly fine. Before OBS 5.49 the variance shrank with the resemblance
        weight alone, which made analogy reduce doubt even when the analogues disagreed (M2 failed)."""
        g = self.grounding
        S = g.S.unsqueeze(-1)
        Y = g.G_obj * S
        Vt = g.v + (1 - S) * g.v0 + S * (1 - S) * g.G_obj ** 2
        touched = (g.v < 0.5 * g.v0).any(-1).float(); touched[:, 0] = 0.0             # (B, P)
        if self.analogy:
            d2 = (g.beta.unsqueeze(2) - g.beta.unsqueeze(1)) ** 2                     # (B, P, P)
            w = torch.exp(-d2 / (2 * self.sigma_beta ** 2)) * touched.unsqueeze(1)
            w = w * (1.0 - torch.eye(N_PLANES, device=self.device)).unsqueeze(0)
            w = w * g.seen.unsqueeze(-1)                       # a kind's resemblance is known once it has been seen moving
            den = 1.0 + w.sum(-1, keepdim=True)                                       # 'anything' has weight 1
            prior = torch.einsum("bpq,bqk->bpk", w, Y) / den
            m2 = (torch.einsum("bpq,bqk->bpk", w, Vt + Y ** 2) + g.v0) / den          # E[y^2]: 'anything' adds v0
            pvar = m2 - prior ** 2
        else:
            prior = torch.zeros_like(Y); pvar = torch.full_like(Y, float(g.v0))
        v_min = g.kmin / (1 - g.kmin) * g.rmin
        pvar = pvar.clamp(min=v_min)
        t = touched.unsqueeze(-1) > 0
        return torch.where(t, Y, prior), torch.where(t, Vt, pvar.expand_as(Vt))

    def _sample_beliefs(self, Y, V):
        """Posterior sampling: act on one plausible belief, redrawn every `ts_every` steps — what is known stays put, what
        is doubted is sometimes worth trying. Exploration from MU's own uncertainty, no curiosity bonus."""
        if not self.thompson:
            return Y
        if self._ts_eps is None or self._ts_t % self.ts_every == 0:
            self._ts_eps = torch.randn(Y.shape, generator=self.gen).to(self.device)
        self._ts_t += 1
        Ys = Y + V.clamp(min=0).sqrt() * self._ts_eps
        Ys[..., 1] = Ys[..., 1].clamp(min=0.0)                                        # contact does not heal
        Ys[..., 3] = Ys[..., 3].clamp(0.0, 1.0)                                       # blocking is a probability
        return Ys

    # ------------------------------------------------------------------ value from the body (math/16 §3.0)
    @staticmethod
    def _felt_value(dE, dD, e, d):
        before = (1 - e) ** 2 + d ** 2
        e2 = (e + dE).clamp(0, 1); d2 = (d + dD).clamp(0, 1)
        after = torch.where((e2 <= 0) | (d2 >= 1), torch.full_like(e2, 2.0), (1 - e2) ** 2 + d2 ** 2)
        return before - after

    def _plan(self, planes, Yk, e_f, d_f, dsum):
        """Batched value iteration over the agent's own moves; returns (B, 5) action values at the agent's cell and
        the immediate predicted value of each move."""
        B, G = planes.shape[0], self.G
        cell = torch.einsum("bpij,bpk->bkij", planes[:, 1:], Yk[:, 1:])               # (B, K, G, G)
        dE, dD, blocked = cell[:, 0], cell[:, 1].clamp(min=0), cell[:, 3] > 0.5
        e, d, ds = e_f.view(B, 1, 1), d_f.view(B, 1, 1), dsum.view(B, 1, 1)
        move_e = -self.drain * self.move_mult * (1 + self.c_dmg * ds)
        rest_e = -self.drain * (1 + self.c_dmg * ds)
        # expected harm per step from moving things next to a cell (they step onto you): how often they move x harm
        mover = torch.einsum("bpij,bp->bij", planes[:, 1:], (self.grounding.beta[:, 1:] / 4) * Yk[:, 1:, 1].clamp(min=0))
        risk_d = sum(_nb(mover, dr, dc, 0.0) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)))
        terminal = (dE > 0.02) & ~blocked                                             # eating ends the imagined path
        avg_drain = 0.5 * (move_e + rest_e)                                           # per imagined step, roughly
        V = torch.zeros(B, G, G, device=planes.device)
        for i in range(self.H):
            # imagination drains the body: i iterations before the horizon the agent is (H-1-i) steps into the future,
            # so it feels the energy it will have THEN (resting while hungry ends in starvation inside the horizon)
            e_t = (e + (self.H - 1 - i) * avg_drain).clamp(min=0.0)
            enter = self._felt_value(move_e + dE, dD + risk_d, e_t, d)                # step into a free cell
            bump = self._felt_value(move_e + dE, dD, e_t, d)                          # push against a blocking thing
            rest = self._felt_value(rest_e.expand(B, G, G), (-self.heal) * (d > 0).float() + risk_d, e_t, d)
            wall_bump = self._felt_value(move_e, torch.zeros_like(dD), e_t, d)
            Qs = [rest + self.gamma * V]
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                inb = _nb(torch.ones_like(V), dr, dc, 0.0) > 0
                blk = _nb(blocked.float(), dr, dc, 1.0) > 0
                term = _nb(terminal.float(), dr, dc, 0.0) > 0
                q_free = _nb(enter, dr, dc, 0.0) + self.gamma * _nb(V, dr, dc, 0.0) * (~term).float()
                q_blk = torch.where(inb, _nb(bump, dr, dc, 0.0), wall_bump) + self.gamma * V
                Qs.append(torch.where(blk, q_blk, q_free))
            V = torch.stack(Qs, 0).max(0).values
        ag = planes[:, 0].flatten(1).argmax(1); ar, ac = ag // G, ag % G
        bi = torch.arange(B, device=planes.device)
        q_at = torch.stack([Q[bi, ar, ac] for Q in Qs], 1)                            # (B, 5) last-iteration Q
        imm = [rest[bi, ar, ac]]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            inb = _nb(torch.ones_like(V), dr, dc, 0.0)[bi, ar, ac] > 0
            blk = _nb(blocked.float(), dr, dc, 1.0)[bi, ar, ac] > 0
            imm.append(torch.where(blk, torch.where(inb, _nb(bump, dr, dc, 0.0)[bi, ar, ac], wall_bump[bi, ar, ac]),
                                   _nb(enter, dr, dc, 0.0)[bi, ar, ac]))
        return q_at, torch.stack(imm, 1)

    # ------------------------------------------------------------------ one step
    def _act(self, planes, body, greedy: bool):
        g = self.grounding
        off = self._emotion_off()
        e, d = body[:, 0], body[:, 1:5]
        if off:                                                                       # no felt body: a neutral default
            e_f = torch.full_like(e, 0.5); d_f = torch.zeros_like(e); dsum = torch.zeros_like(e)
        else:
            e_f, d_f, dsum = e, d.max(1).values, d.sum(1)
        Yk = self._sample_beliefs(*self._beliefs())
        q_at, imm = self._plan(planes, Yk, e_f, d_f, dsum)
        explore = (self.jump_timer > 0) & (self.jump_opt == OPTIONS.index("explore"))
        temp = self.temp * (1.0 + 9.0 * explore.float())                              # a jump to explore: looser choices
        if greedy:
            intent = q_at.argmax(1)
        else:
            p = torch.softmax(q_at / temp.clamp(min=1e-4).unsqueeze(1), 1).cpu()
            intent = torch.multinomial(p, 1, generator=self.gen).squeeze(1).to(self.device)
        bi = torch.arange(self.B, device=self.device)
        self.pred_v = imm[bi, intent]
        self.z = torch.stack([1 - e_f, d_f, self.progress, g.omega, self.mood, (self.jump_timer > 0).float()], 1)
        if off:
            self.z = torch.zeros_like(self.z)
        return intent, q_at

    def _after_step(self, body, b2, live, rebirth):
        """Emotion integrates the outcome; the doubt memory and the jump memory learn; a jump may start."""
        g = self.grounding
        off = self._emotion_off()
        D = lambda b: (1 - b[:, 0]) ** 2 + b[:, 1:5].max(1).values ** 2
        died = live & ((b2[:, 0] <= 0) | (b2[:, 1:5].max(1).values >= 1))
        real = D(body) - torch.where(died, torch.full_like(b2[:, 0], 2.0), D(b2))
        surprise = g.omega
        self.mood = torch.where(live, 0.95 * self.mood + 0.05 * surprise, self.mood)
        self.progress = torch.where(live, 0.9 * self.progress + 0.1 * (real - self.pred_v), self.progress)
        self.d_trend = torch.where(live, 0.9 * self.d_trend + 0.1 * (-real), self.d_trend)   # > 0: the need keeps growing
        alarmed = (self.mood > 0.02).long()
        if not g.frozen:
            self.grounding.expo[torch.arange(self.B, device=self.device), alarmed] += live.float()
            self.grounding.chg[torch.arange(self.B, device=self.device), alarmed] += g.em_omega * live.float().unsqueeze(1)
        # doubt: how often things changed when I felt like this (alarmed / calm) — the emotion -> memory link
        if self.em_link and not self.em_lesion and not off:
            a0, b0 = g.q0 * 2000.0, 2000.0
            q = (a0 + g.chg[torch.arange(self.B, device=self.device), alarmed]) / (b0 + g.expo[torch.arange(self.B, device=self.device), alarmed].unsqueeze(1))
        else:
            q = g.q0
        g.step_hazard(q)
        # the jump (math/16 §3.4)
        if self.jump_enabled and not off:
            need = 1 - b2[:, 0]
            nbin = (need * 3).long().clamp(0, 2)
            ending = (self.jump_timer == 1) & live
            if ending.any() and not g.frozen:
                idx = torch.nonzero(ending).squeeze(1)
                gain = self.jump_D0[idx] - D(b2)[idx]                                 # drive relief after the jump
                bb, oo = self.jump_bin[idx], self.jump_opt[idx]
                n = g.meta_n[idx, bb, oo]
                g.meta_mu[idx, bb, oo] = (g.meta_mu[idx, bb, oo] * n + gain) / (n + 1)
                g.meta_n[idx, bb, oo] = n + 1
            self.jump_timer = (self.jump_timer - live.float()).clamp(min=0)
            # stuck (IDEA §0): "the current way of acting cannot reach what you need" — need is high and still growing
            stuck = live & (self.d_trend > 0) & (need > self.stuck_need)
            self.stuck_cnt = torch.where(stuck, self.stuck_cnt + 1, torch.zeros_like(self.stuck_cnt))
            start = (self.stuck_cnt >= self.stuck_steps) & (self.jump_timer <= 0)
            if start.any():
                idx = torch.nonzero(start).squeeze(1)
                nb_ = nbin[idx]
                mu, n = g.meta_mu[idx, nb_], g.meta_n[idx, nb_]                       # (k, options)
                noise = torch.randn(mu.shape, generator=self.gen).to(self.device) * 0.05 / torch.sqrt(n + 1)
                choice = (mu + noise).argmax(1)                                       # felt memory, with doubt
                self.jump_opt[idx] = choice; self.jump_bin[idx] = nb_; self.jump_D0[idx] = D(b2)[idx]
                self.jump_timer[idx] = float(self.jump_len); self.stuck_cnt[idx] = 0
                dbt = idx[choice == OPTIONS.index("doubt_all")]
                if len(dbt) and not g.frozen:
                    g.S[dbt] = g.S[dbt].clamp(max=0.3)
        if rebirth.any():
            self._reset_emotion(rebirth)

    # ------------------------------------------------------------------ rollout (ChildEmergent's buffer keys)
    @torch.no_grad()
    def rollout(self, world, greedy: bool = False, with_traces: bool = False) -> dict:
        B = self.B
        keys = ["planes", "body", "actions", "action_id", "mask", "terminal", "truncated", "rebirth", "life_step", "novel",
                "Dtil", "G_obj", "k_food", "k_haz", "k_nut", "k_frag", "latent", "contact", "ate", "rewards", "z", "u", "h",
                "logits", "bm_err", "errs", "U", "k_inv", "meaning_switch", "gift", "em_upd", "em_omega", "em_dt"]
        buf = {k: [] for k in keys}
        zB = lambda: torch.zeros(B, dtype=torch.bool, device=self.device)
        for _ in range(self.T):
            planes, body = self.obs
            intent, q_at = self._act(planes, body, greedy)
            action_id = self.grounding.map_intent(intent)
            G_now = self.grounding.readout().clone()
            (p2, b2), r, info = world.step(action_id.cpu())
            p2, b2 = p2.to(self.device), b2.to(self.device)
            info = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in info.items()}
            live = info["mask"]
            ordinary = live & ~info["terminal"] & ~info["truncated"] & ~info["rebirth"]
            self.grounding.update(planes, body, action_id, p2, b2, live & ~info["terminal"] & ~info["truncated"])
            self._update_signatures(planes, p2, ordinary)
            self._after_step(body, b2, live, info["rebirth"])
            self.prev_planes = planes
            for k, v in (("planes", planes), ("body", body), ("actions", intent), ("action_id", action_id), ("mask", live),
                         ("terminal", info["terminal"]), ("truncated", info["truncated"]), ("rebirth", info["rebirth"]),
                         ("life_step", info["life_step"]), ("novel", info.get("novel_contact", zB())),
                         ("G_obj", G_now), ("k_food", info["k_food"]), ("k_haz", info["k_haz"]), ("k_nut", info["k_nut"]),
                         ("k_frag", info["k_frag"]), ("latent", info["latent_switch"]), ("contact", info["hazard_contact"]),
                         ("ate", info["ate"]), ("rewards", r.to(self.device)), ("z", self.z.clone()),
                         ("u", self.z.clone()), ("h", torch.zeros(B, 1, device=self.device)), ("logits", q_at),
                         ("bm_err", torch.zeros(B, device=self.device)), ("errs", torch.zeros(B, 2, device=self.device)),
                         ("U", torch.zeros(B, N_PLANES, device=self.device)),
                         ("k_inv", info.get("k_inv", torch.zeros(B, dtype=torch.long, device=self.device))),
                         ("meaning_switch", info.get("meaning_switch", zB())),
                         ("gift", info.get("gift_food", zB()) | info.get("gift_haz", zB())),
                         ("em_upd", self.grounding.em_upd), ("em_omega", self.grounding.em_omega), ("em_dt", self.grounding.em_dt)):
                buf[k].append(v)
            buf["Dtil"].append(torch.where(live, info["D_after"],
                                           torch.where(info["rebirth"], torch.zeros(B, device=self.device), torch.ones(B, device=self.device))))
            self.obs = (p2, b2)
        return {k: torch.stack(v) for k, v in buf.items() if len(v)}

    def evaluate(self, eval_world, n_rollouts: int = 2, greedy: bool = True, with_traces: bool = False, seed: int = 0,
                 keep_beliefs: bool = False) -> dict:
        emo = ("progress", "mood", "stuck_cnt", "jump_timer", "jump_opt", "jump_D0", "jump_bin", "pred_v", "d_trend")
        saved = (self.obs, self.prev_planes, self.grounding.state(), {k: getattr(self, k).clone() for k in emo})
        self.attach(eval_world.reset(seed))
        levels, deaths, lives, tr = [], 0, [], []
        for _ in range(n_rollouts):
            buf = self.rollout(eval_world, greedy=greedy, with_traces=with_traces)
            levels.append(float(-buf["Dtil"].mean())); deaths += int(buf["terminal"].sum())
            lives.extend(buf["life_step"][buf["terminal"]].tolist())
            if with_traces:
                d = {k: buf[k].detach().cpu().numpy() for k in ("z", "u", "body", "Dtil", "k_food", "k_haz", "k_nut", "k_frag",
                                                               "latent", "contact", "ate", "rebirth", "terminal", "mask", "bm_err",
                                                               "logits", "actions", "G_obj", "errs", "action_id", "U", "k_inv",
                                                               "meaning_switch", "gift")}
                pl = buf["planes"].detach().cpu().numpy()
                d["planes_packed"] = np.packbits(pl.reshape(pl.shape[0], pl.shape[1], -1).astype(np.uint8), axis=-1)
                d["planes_dim"] = np.array(pl.shape[2:])
                tr.append(d)
        self.obs, self.prev_planes, g_state, emo_state = saved
        for k, v in emo_state.items():
            setattr(self, k, v)
        if not keep_beliefs:
            self.grounding.load(g_state)
        out = dict(level=float(np.mean(levels)), deaths=deaths, mean_life=float(np.mean(lives)) if lives else float(self.T * n_rollouts))
        if with_traces:
            out["traces"] = {k: (tr[0][k] if k == "planes_dim" else np.concatenate([t[k] for t in tr], 0)) for k in tr[0]}
        return out
