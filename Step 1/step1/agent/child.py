"""ChildEmergent: the four modules, recurrent PPO, and the sender-gradient hooks (IDEA §4, §6).

Gradient paths (IDEA §4.6): L_PPO -> actor, perception, mode (via z~). L_body -> body model,
perception. L_comm (through the parent's log-prob) -> mode only, via parameter snapshots
(math/03). Nothing else touches z.
"""
from __future__ import annotations

from collections import OrderedDict
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from ..config import N_ACTIONS, BODY_DIM, N_PLANES
from .modules import (Perception, BodyModel, ModeModule, ActorCritic, count_params,
                      BODY_TARGET_DIM, GUT_DIM)
from .grounding import Grounding, K_OBJ


class ChildEmergent:
    def __init__(self, acfg: dict, world, seed: int, rollout_len: int, device: str = "cpu"):
        torch.manual_seed(int(seed))
        self.device = torch.device(device)
        pc, bm, md, ac = acfg["perception"], acfg["body_model"], acfg["mode"], acfg["actor"]
        gc = acfg.get("grounding", {})
        self.grounding = Grounding(world.B, self.device, gc.get("eta_obj", 0.3), gc.get("eta_act", 0.3), gc.get("enabled", True),
                                   uncertainty=bool(gc.get("uncertainty", False)), unc_q=float(gc.get("unc_q", 0.002)),
                                   unc_kappa=float(gc.get("unc_kappa", 0.1)), unc_mode=str(gc.get("unc_mode", "abs")),
                                   perceive=str(gc.get("perceive", "consequence")), map_actions=bool(gc.get("map_actions", True)),
                                   first_full=bool(gc.get("first_full", False)), mem_rule=gc.get("mem_rule"),
                                   bayes_q=float(gc.get("bayes_q", 1e-4)))
        # ADR-E45 (math/13): the developed gut feeling. "mode" = into the emotion system (our child: it reaches action
        # only through z); "body_slots" = straight into the body vector's spare slots (CONTROL only: a body-seeing
        # plain actor gets the same information without the emotion route). Needs the belief tables (grounding on).
        self.gut_fast = str(acfg.get("gut", {}).get("fast", "off"))
        assert self.gut_fast in ("off", "mode", "body_slots"), self.gut_fast
        assert self.gut_fast == "off" or self.grounding.enabled, "the fast gut reads the belief tables: grounding must be on"
        # ADR-E43 social referencing: the parent's own affect reaction enters the child's MODE module (its
        # emotional system), so it can reach action only through the child's own z (math/11)
        self.social = bool(acfg.get("social", {}).get("enabled", False))
        # expression: "gut" = the parent's somatic marker (its body model's predicted body change for each move
        # in the child's scene); "z" = the parent's affect (OBS 5.32: carries no scene information by design)
        self.social_expr_kind = str(acfg.get("social", {}).get("expr", "gut"))
        # "sides" (OBS 5.33): for each cell next to the child, what the PARENT's belief tables say touching it does
        # to a body (dEnergy, dDamage) — the parent's as-if bodily consequence per direction, 8 numbers
        self.n_social = ({"gut": GUT_DIM, "z": int(md["z_dim"]), "sides": 8}[self.social_expr_kind]) if self.social else 0
        self.n_extra = self.grounding.n_scalars + self.n_social + (GUT_DIM if self.gut_fast == "mode" else 0)
        self.watcher = None                                  # ParentMind or None (generation 0, or alone)
        self.social_expr = torch.zeros(world.B, self.n_social, device=self.device)
        self.perception = Perception(world.G, pc["conv1"], pc["conv2"], pc["feat"], in_ch=self.grounding.in_channels).to(self.device)
        self.body_model = BodyModel(pc["feat"], bm["hidden"]).to(self.device)
        self.mode = ModeModule(pc["feat"], GUT_DIM, md["gru_hidden"], md["z_dim"], md["ema"], md["noise_std"], extra_in=self.n_extra).to(self.device)
        self.plan_max = int(acfg.get("plan_max", 1))          # 1 = off (the default; no extra cost)
        # ADR-E42 co-regulation: a call action (cost per crying step, in energy) and an optional caregiver
        cc = acfg.get("call", {})
        self.n_call = 2 if cc.get("enabled", False) else 1
        self.call_cost = float(cc.get("cost", 0.03))
        self.carer = None                                    # set by the family loop; None = nobody listens
        self.actor = ActorCritic(pc["feat"], md["z_dim"], ac["hidden"], sees_body=bool(ac.get("sees_body", False)),
                                 n_depth=self.plan_max, n_call=self.n_call).to(self.device)
        # ADR-E46 (math/14 §3): EMOTION TELLS MEMORY WHEN THE WORLD MAY HAVE CHANGED. A readout of the emotion system's
        # state (GRU state and z) gives every memory row a per-step change probability. It is fitted by EM to the
        # memory's own posterior change probabilities at contacts; the emotion system itself is not trained by it.
        self.em_link = bool(gc.get("em_link", False))
        assert not self.em_link or self.grounding.bayes, "em_link needs the Bayesian memory (grounding.mem_rule: bayes)"
        self.em_head, self.em_lesion = None, False
        if self.em_link:
            self.em_head = nn.Linear(int(md["gru_hidden"]) + int(md["z_dim"]), N_PLANES).to(self.device)
            nn.init.zeros_(self.em_head.weight)
            nn.init.constant_(self.em_head.bias, math.log(self.grounding.q0 / (1.0 - self.grounding.q0)))
            self.em_opt = torch.optim.Adam(self.em_head.parameters(), lr=float(gc.get("em_lr", 1e-2)))
            self.em_steps = int(gc.get("em_steps", 10))
        self.ppo, self.comm = acfg["ppo"], acfg["comm"]
        self.lambda_body = float(acfg.get("body_loss_coef", 1.0))
        self.base_lr = float(self.ppo["base_lr"])
        self.T = int(rollout_len)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.base_lr, eps=float(self.ppo["adam_eps"]))
        self.sender_opt = torch.optim.Adam(self.mode.parameters(), lr=float(self.comm.get("lr", 3e-4)))
        self.n_params = count_params(*self.modules())
        assert self.n_params < int(acfg["param_budget"]), self.n_params
        self.B = world.B
        self.z_dim = md["z_dim"]
        self.sigma = float(md["noise_std"])
        self.reset_on_rebirth = bool(md.get("reset_on_rebirth", True))
        self.gen = torch.Generator(device=self.device); self.gen.manual_seed(int(seed))
        self.h, self.z = self.mode.initial_state(self.B, self.device)
        self.pending_reset = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        self.obs = None
        self.buf = None
        self.intervention = None      # None | dict(kind='clamp', v=(4,), value=float) | dict(kind='zero'|'shuffle')
        self.occlude = None           # a slice of the body vector to remove at evaluation (probe B11)
        # ADR-E35 bounded compute (pressure P2), revised 2026-09-27: lookahead depth is an ACTION the child
        # samples each step for its next step (per child), charged in energy. It was a fixed function of the
        # batch-mean z[0] with no learning signal, which rounded to depth 2 for everyone (OBS 5.22).
        self.plan_cost = float(acfg.get("plan_cost", 0.5))    # extra drain units per extra step
        self.next_depth = torch.ones(world.B, dtype=torch.long, device=self.device)
        self.chunk = int(self.ppo.get("chunk", 32)); self.burn_in = int(self.ppo.get("burn_in", 8))

    # ------------------------------------------------------------------ plumbing
    def modules(self):
        return [self.perception, self.body_model, self.mode, self.actor]

    def parameters(self):
        return [p for m in self.modules() for p in m.parameters()]

    def attach(self, obs):
        self.obs = (obs[0].to(self.device), obs[1].to(self.device))
        self.h, self.z = self.mode.initial_state(self.B, self.device)
        self.pending_reset = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        self.next_depth = torch.ones(self.B, dtype=torch.long, device=self.device)
        self.buf = None

    def _dev(self, x):
        return x.to(self.device, non_blocking=True)

    def _apply_intervention(self, zt: torch.Tensor) -> torch.Tensor:
        iv = self.intervention
        if iv is None:
            return zt
        if iv["kind"] == "zero":
            return torch.zeros_like(zt)
        if iv["kind"] == "shuffle":                       # break the z-state link, keep the marginal
            return zt[torch.randperm(zt.shape[0], generator=self.gen, device=zt.device)]
        if iv["kind"] == "clamp":                         # fix the component along v at a chosen value
            v = torch.as_tensor(iv["v"], dtype=zt.dtype, device=zt.device); v = v / (v.norm() + 1e-8)
            proj = (zt @ v).unsqueeze(1) * v
            return zt - proj + float(iv["value"]) * v
        raise ValueError(iv["kind"])

    def snapshot(self) -> OrderedDict:
        out = OrderedDict()
        for name, m in zip(("perception", "body_model", "mode", "actor"), self.modules()):
            for n, p in m.named_parameters():
                out[f"{name}.{n}"] = p.detach().cpu().clone()
        # world knowledge in body terms: the mean grounding over envs (tables are per env)
        out["grounding.G_obj"] = self.grounding.G_obj.mean(0).cpu().clone()
        out["grounding.G_act"] = self.grounding.G_act.mean(0).cpu().clone()
        if self.grounding.uncertainty:                # inherited confidence travels with the beliefs (math/05 §4)
            out["grounding.age"] = self.grounding.age.clamp(max=1e6).mean(0).cpu().clone()
            out["grounding.m"] = self.grounding.m.mean(0).cpu().clone()
            out["grounding.ms"] = self.grounding.ms.mean(0).cpu().clone()
        if self.grounding.first_full:
            out["grounding.n"] = self.grounding.n.mean(0).cpu().clone()
        if self.em_head is not None:
            for n_, p_ in self.em_head.named_parameters():
                out[f"em_head.{n_}"] = p_.detach().cpu().clone()
        return out

    def load(self, snap: OrderedDict):
        with torch.no_grad():
            for name, m in zip(("perception", "body_model", "mode", "actor"), self.modules()):
                for n, p in m.named_parameters():
                    p.copy_(snap[f"{name}.{n}"].to(p.device, p.dtype))
            if "grounding.G_obj" in snap:
                self.grounding.G_obj[:] = snap["grounding.G_obj"].to(self.device)
                self.grounding.G_act[:] = snap["grounding.G_act"].to(self.device)
                if self.grounding.first_full:     # loaded beliefs count as experienced, not overwritten at the next contact
                    known = (self.grounding.G_obj.abs().sum(-1) > 0).float() * 1e3
                    self.grounding.n[:] = snap["grounding.n"].to(self.device) if "grounding.n" in snap else known
                if self.grounding.bayes:          # loaded beliefs count as well known (variance at its floor)
                    g = self.grounding
                    known = (g.G_obj.abs().sum(-1, keepdim=True) > 0).expand_as(g.v)
                    g.v[:] = torch.where(known, torch.full_like(g.v, g.kmin / (1 - g.kmin) * g.r0), torch.full_like(g.v, g.v0))
            if self.em_head is not None and "em_head.weight" in snap:
                for n_, p_ in self.em_head.named_parameters():
                    p_.copy_(snap[f"em_head.{n_}"].to(p_.device, p_.dtype))
            if "grounding.age" in snap and self.grounding.uncertainty:
                self.grounding.age[:] = snap["grounding.age"].to(self.device)
                self.grounding.m[:] = snap["grounding.m"].to(self.device)
                if "grounding.ms" in snap:
                    self.grounding.ms[:] = snap["grounding.ms"].to(self.device)

    def _asvec(self, x, B: int):
        """float -> (B,) tensor; (B,) tensor -> itself. Lets every knob be per-environment (ADR-E31)."""
        if torch.is_tensor(x):
            return x.detach().to(self.device, torch.float32).reshape(-1)
        return torch.full((B,), float(x), dtype=torch.float32, device=self.device)

    def set_lr(self, scale):
        # one optimizer -> the learning rate cannot be per-env; use the batch mean if given a vector
        v = float(scale.mean()) if torch.is_tensor(scale) else float(scale)
        for g in self.optimizer.param_groups:
            g["lr"] = self.base_lr * v

    # ------------------------------------------------------------------ one forward step
    def _errs(self, planes=None):
        if not self.n_extra:
            return None
        cols = []
        if self.grounding.n_scalars:
            cols = [self.grounding.err_obj, self.grounding.err_act]
            if self.grounding.uncertainty:
                cols.append(self.grounding.unc_in_view(planes) if planes is not None else torch.zeros_like(cols[0]))
            if self.grounding.bayes:                                  # math/14: memory's surprise -> emotion system
                cols.append(self.grounding.omega)
        x = torch.stack(cols, 1) if cols else torch.zeros(self.B, 0, device=self.device)
        if self.gut_fast == "mode":                               # the developed gut feeling -> emotion system
            if planes is not None:
                gf = self.grounding.fast_gut(planes)
            else:
                gf = torch.zeros(x.shape[0], GUT_DIM, device=self.device)
            x = torch.cat([x[:gf.shape[0]], gf], 1)
        if self.n_social:
            se = self.social_expr
            if planes is not None and se.shape[0] != planes.shape[0]:
                se = torch.zeros(planes.shape[0], self.n_social, device=self.device)
            x = torch.cat([x[:se.shape[0]] if x.shape[0] != se.shape[0] else x, se], 1)
        return x

    def _occlude(self, body):
        """Probe B11: a removed sense is replaced by the body model's own prediction of it, with a
        missing-flag set, rather than by a zero (which would be a lie the agent cannot detect)."""
        if self.occlude is None:
            return body
        b = body.clone()
        b[:, self.occlude] = 0.0
        n_bits = body.shape[1] - 18
        if n_bits > 0:
            lo = self.occlude.start or 0
            hi = self.occlude.stop if self.occlude.stop is not None else lo + 1
            b[:, 18 + lo:18 + min(hi, n_bits)] = 1.0
        return b

    def _plan_depth(self, z):
        """Per-child depth for THIS step: what each child chose at its previous step (1..plan_max)."""
        if self.plan_max <= 1:
            return 1
        return self.next_depth if self.next_depth.shape[0] == z.shape[0] else torch.ones(z.shape[0], dtype=torch.long, device=z.device)

    def _forward_step(self, planes, body, h, z, eps, G_obj=None, errs=None, U=None):
        body = self._occlude(body)
        f = self.perception(self.grounding.encode(planes, G_obj, U))
        depth = self._plan_depth(z)
        self._last_depth = depth
        gut = self.body_model.gut(f, body, depth=depth)
        h2, z2, u = self.mode(f, body, gut, h, z, errs if self.n_extra else None)
        zt = self._apply_intervention(z2 + self.sigma * eps)
        logits, v, self._last_logits_d, self._last_logits_c = self.actor(f, body, zt, with_depth=True)
        return f, gut, h2, z2, u, zt, logits, v

    # ------------------------------------------------------------------ rollout
    @torch.no_grad()
    def rollout(self, world, greedy: bool = False, with_traces: bool = False) -> dict:
        B, T = self.B, self.T
        keys = ["planes", "body", "gut", "actions", "logp", "values", "rewards", "mask", "terminal",
                "truncated", "v_final", "eps", "reset", "h", "z", "u", "Dtil", "k_food", "k_haz", "k_nut", "k_frag", "latent",
                "contact", "ate", "rebirth", "life_step", "bm_err", "logits", "novel", "G_obj", "errs", "action_id",
                "U", "k_inv", "meaning_switch", "gift", "dact", "logp_d", "cact", "logp_c", "tend", "em_upd", "em_omega", "em_dt"]
        buf = {k: [] for k in keys}
        h0, z0 = self.h.clone(), self.z.clone()
        depths = []
        for t in range(T):
            reset = self.pending_reset.clone()
            if reset.any():
                self.h = self.h * (~reset).float().unsqueeze(1); self.z = self.z * (~reset).float().unsqueeze(1)
            planes, body = self.obs
            if self.gut_fast == "body_slots":                     # CONTROL: the same gut, handed to the actor directly
                body = body.clone(); body[:, 18:18 + GUT_DIM] = self.grounding.fast_gut(planes)
            eps = torch.randn(B, self.z_dim, generator=self.gen, device=self.device)
            if self.n_social:                              # the parent watches this child's scene and reacts
                self.social_expr = (self.watcher.react(planes, reset) if self.watcher is not None
                                    else torch.zeros(B, self.n_social, device=self.device))
            G_now = self.grounding.readout().clone(); errs_now = self._errs(planes)
            U_now = self.grounding.U() if self.grounding.uncertainty else torch.zeros(B, G_now.shape[1], device=self.device)
            f, gut, h2, z2, u, zt, logits, v = self._forward_step(planes, body, self.h, self.z, eps, G_now, errs_now, U_now)
            depths.append(float(torch.as_tensor(self._last_depth, dtype=torch.float32).mean()))
            if self.plan_max > 1:                          # the thinking action for the next step
                pd = F.softmax(self._last_logits_d, -1)
                dnext = pd.argmax(-1) if greedy else torch.multinomial(pd, 1, generator=self.gen).squeeze(1)
                logp_d = F.log_softmax(self._last_logits_d, -1).gather(1, dnext.unsqueeze(1)).squeeze(1)
                buf["dact"].append(dnext); buf["logp_d"].append(logp_d)
            if greedy:
                a = logits.argmax(-1)
            else:
                a = torch.multinomial(F.softmax(logits, -1), 1, generator=self.gen).squeeze(1)
            logp = F.log_softmax(logits, -1).gather(1, a.unsqueeze(1)).squeeze(1)
            action_id = self.grounding.map_intent(a)                       # intent -> executed action id
            cost_units = None
            if self.plan_max > 1:                          # per-child cost of the depth used THIS step
                cost_units = self.plan_cost * (self._last_depth - 1).float()
            relief = torch.zeros(B, device=self.device)
            if self.n_call > 1:                            # ADR-E42: call, and maybe be tended
                pc_ = F.softmax(self._last_logits_c, -1)
                call = pc_.argmax(-1) if greedy else torch.multinomial(pc_, 1, generator=self.gen).squeeze(1)
                logp_c = F.log_softmax(self._last_logits_c, -1).gather(1, call.unsqueeze(1)).squeeze(1)
                buf["cact"].append(call); buf["logp_c"].append(logp_c)
                # a crying step costs energy in drive units of the move cost: drain x (move + cost units)
                cc_units = (self.call_cost / 0.01) * call.float()          # 0.03 energy = 3 drain units
                cost_units = cc_units if cost_units is None else cost_units + cc_units
                tend = torch.zeros(B, dtype=torch.bool, device=self.device)
                if self.carer is not None:
                    tend = self.carer.act(call, self._dev(world.alive))       # only a living child can be tended
                    relief_c, relief_p = world.apply_tend(tend.cpu(), self.carer.kf, self.carer.kh)
                    relief = self._dev(relief_c)
                    self.carer.record(relief_p, tend)
                buf["tend"].append(tend)
            if cost_units is not None:
                world.think_cost_units = cost_units.cpu()
            (p2, b2), r, info = world.step(action_id.cpu())
            p2, b2, r = self._dev(p2), self._dev(b2), self._dev(r)
            r = r + relief                                 # the child's relief from being tended is its reward
            info = {k: (self._dev(v) if torch.is_tensor(v) else v) for k, v in info.items()}
            self.grounding.update(planes, body, action_id, p2, b2,
                                  info["mask"] & ~info["terminal"] & ~info["truncated"])
            if self.grounding.bayes:                       # math/14 §3: a step passes; emotion sets the change rate
                buf["em_upd"].append(self.grounding.em_upd); buf["em_omega"].append(self.grounding.em_omega)
                buf["em_dt"].append(self.grounding.em_dt)
                self.grounding.step_hazard(self._hazard(h2, z2))
            v_final = torch.zeros(B, device=self.device)
            if info["truncated"].any():
                idx = torch.nonzero(info["truncated"]).squeeze(1)
                pf, bf = info["final_obs"]; pf, bf = self._dev(pf), self._dev(bf)
                ff = self.perception(self.grounding.encode(pf[idx], self.grounding.readout()[idx], self.grounding.U()[idx])); gg = self.body_model.gut(ff, bf[idx])
                _, zz, _ = self.mode(ff, bf[idx], gg, h2[idx], z2[idx], (self._errs(pf)[idx] if self.n_extra else None))
                _, vf = self.actor(ff, bf[idx], zz)
                v_final[idx] = vf
            # body-model one-step error for the executed action (for C4 / traces)
            if with_traces:
                pred = self.body_model(f, body, F.one_hot(a, N_ACTIONS).float())
                bm_err = (pred - b2[:, :BODY_TARGET_DIM]).abs().mean(1)
                buf["bm_err"].append(bm_err); buf["logits"].append(logits)
            for k, val in (("planes", planes), ("body", body), ("gut", gut), ("actions", a), ("logp", logp),
                           ("values", v), ("rewards", r), ("mask", info["mask"]), ("terminal", info["terminal"]),
                           ("truncated", info["truncated"]), ("v_final", v_final), ("eps", eps), ("reset", reset),
                           ("h", h2), ("z", z2), ("u", u), ("k_food", info["k_food"]), ("k_haz", info["k_haz"]),
                           ("k_nut", info["k_nut"]), ("k_frag", info["k_frag"]), ("latent", info["latent_switch"]),
                           ("contact", info["hazard_contact"]), ("ate", info["ate"]), ("rebirth", info["rebirth"]),
                           ("life_step", info["life_step"]), ("novel", info.get("novel_contact", torch.zeros(B, dtype=torch.bool, device=self.device))),
                           ("G_obj", G_now), ("errs", errs_now if errs_now is not None else torch.zeros(B, 2, device=self.device)),
                           ("action_id", action_id), ("U", U_now),
                           ("k_inv", info.get("k_inv", torch.zeros(B, dtype=torch.long, device=self.device))),
                           ("meaning_switch", info.get("meaning_switch", torch.zeros(B, dtype=torch.bool, device=self.device))),
                           ("gift", info.get("gift_food", torch.zeros(B, dtype=torch.bool, device=self.device))
                                    | info.get("gift_haz", torch.zeros(B, dtype=torch.bool, device=self.device)))):
                buf[k].append(val)
            buf["Dtil"].append(torch.where(info["mask"], info["D_after"],
                                           torch.where(info["rebirth"], torch.zeros(B, device=self.device), torch.ones(B, device=self.device))))
            self.h, self.z = h2, z2
            if self.plan_max > 1:
                self.next_depth = torch.where(info["rebirth"], torch.ones_like(dnext), dnext + 1)
            self.pending_reset = info["rebirth"].clone() if self.reset_on_rebirth else torch.zeros(B, dtype=torch.bool, device=self.device)
            self.obs = (p2, b2)
        self._mean_depth = float(np.mean(depths))          # ADR-E35: logged per update (was never recorded)
        # bootstrap value for the state after the last step
        reset = self.pending_reset
        h = self.h * (~reset).float().unsqueeze(1); z = self.z * (~reset).float().unsqueeze(1)
        planes, body = self.obs
        *_, v_last = self._forward_step(planes, body, h, z, torch.zeros(B, self.z_dim, device=self.device), None, self._errs(planes))
        out = {k: torch.stack(v) for k, v in buf.items() if len(v)}
        out["h0"], out["z0"], out["v_last"] = h0, z0, v_last
        return out

    # ------------------------------------------------------------------ emotion -> memory (ADR-E46, math/14 §3)
    def _hazard(self, h, z):
        """Per-step change probability for every memory row, (B, P). Without the link: the memory's fixed prior.
        Lesions: em_lesion (the link alone) or a zeroed affect channel (the whole emotion system) -> the readout's bias."""
        if self.em_head is None:
            return self.grounding.q0
        x = torch.cat([h, z], -1)
        if self.em_lesion or (self.intervention is not None and self.intervention.get("kind") == "zero"):
            x = torch.zeros_like(x)
        return torch.sigmoid(self.em_head(x))

    def _em_fit(self, buf) -> dict:
        """EM M-step for the change rate: at each contact the memory's posterior change probability Omega is the target
        for the prior h = 1 - (1 - q(x))^dt implied by the emotion readout q(x) at that step. Stop-gradient into the
        emotion system: memory reads emotion, it does not shape it."""
        upd = buf.get("em_upd")
        if upd is None or not bool(upd.any()):
            return dict(em_loss=float("nan"), em_q=float("nan"), em_omega=float("nan"), em_n=0)
        t_i, b_i, p_i = upd.nonzero(as_tuple=True)
        x = torch.cat([buf["h"][t_i, b_i], buf["z"][t_i, b_i]], -1).detach()
        dt = buf["em_dt"][t_i, b_i, p_i].clamp(min=1.0); om = buf["em_omega"][t_i, b_i, p_i]
        for _ in range(self.em_steps):
            logit = self.em_head(x).gather(1, p_i.unsqueeze(1)).squeeze(1)
            log_surv = dt * F.logsigmoid(-logit)                          # log P(no change over dt steps)
            log_h = torch.log((-torch.expm1(log_surv)).clamp(min=1e-12))  # log P(changed)
            loss = -(om * log_h + (1.0 - om) * log_surv).mean()
            self.em_opt.zero_grad(); loss.backward(); self.em_opt.step()
        with torch.no_grad():
            q = torch.sigmoid(self.em_head(x).gather(1, p_i.unsqueeze(1)).squeeze(1))
        return dict(em_loss=float(loss.detach()), em_q=float(q.mean()), em_omega=float(om.mean()), em_n=int(om.numel()))

    # ------------------------------------------------------------------ GAE (math/02: terminal has no bootstrap)
    def _gae(self, buf, gamma, lam: float):
        T, B = buf["rewards"].shape
        dev = buf["rewards"].device
        gamma = gamma if torch.is_tensor(gamma) else torch.full((B,), float(gamma), device=dev)
        gamma = gamma.to(dev, torch.float32).reshape(-1)      # (B,) per-environment discount
        adv = torch.zeros(T, B, device=dev); last = torch.zeros(B, device=dev)
        for t in reversed(range(T)):
            next_v = buf["v_last"] if t == T - 1 else buf["values"][t + 1]
            boundary = buf["terminal"][t] | buf["truncated"][t] | ~buf["mask"][t]
            next_v = torch.where(buf["truncated"][t], buf["v_final"][t], torch.where(boundary, torch.zeros(B, device=dev), next_v))
            nonterm = (~boundary).float()
            delta = buf["rewards"][t] + gamma * next_v - buf["values"][t]
            last = delta + gamma * lam * nonterm * last
            adv[t] = last
        return adv, adv + buf["values"]

    # ------------------------------------------------------------------ PPO epochs with recurrent replay
    def _ppo_epochs(self, buf, adv, ret, ent_coef) -> dict:
        T, B = buf["actions"].shape
        mask = buf["mask"].float()
        m_bool = buf["mask"]
        adv_n = (adv - adv[m_bool].mean()) / (adv[m_bool].std() + 1e-8)
        # transitions whose next observation is a live, same-life observation
        live_next = mask[:-1] * (~buf["terminal"][:-1] & ~buf["truncated"][:-1]).float() * mask[1:]
        nmb = int(self.ppo["minibatches"]); Bm = B // nmb
        clip, vc = float(self.ppo["clip"]), float(self.ppo["value_coef"])
        stats = dict(policy_loss=0.0, value_loss=0.0, entropy=0.0, body_loss=0.0, kl=0.0, clipfrac=0.0, grad_norm=0.0)
        n_mb = 0
        ent_coef_v = ent_coef.detach().to(buf["rewards"].device, torch.float32).reshape(-1) if torch.is_tensor(ent_coef) else None
        C = min(self.chunk, T); assert T % C == 0, (T, C)
        nC = T // C; BI = min(self.burn_in, C)
        for _ in range(int(self.ppo["epochs"])):
            perm = torch.randperm(B, generator=self.gen, device=buf["actions"].device)
            for mi in range(nmb):
                idx = perm[mi * Bm:(mi + 1) * Bm]
                planes = buf["planes"][:, idx].reshape(T * Bm, *buf["planes"].shape[2:])
                Gs = buf["G_obj"][:, idx].reshape(T * Bm, *buf["G_obj"].shape[2:])
                Us = buf["U"][:, idx].reshape(T * Bm, -1)
                f = self.perception(self.grounding.encode(planes, Gs, Us)).view(T, Bm, -1)
                body, gut, eps, reset = buf["body"][:, idx], buf["gut"][:, idx], buf["eps"][:, idx], buf["reset"][:, idx]
                errs = buf["errs"][:, idx]
                # --- chunks in parallel: batch element = (chunk c, env). Init from the STORED state just
                # before the burn-in window (R2D2-style stored state + burn-in), grad only inside the chunk.
                starts = torch.arange(nC, device=f.device) * C                       # (nC,)
                b0 = (starts - BI).clamp(min=0)                                      # burn-in start per chunk
                def stored(key, t_idx):                                              # state before step t_idx
                    return torch.where((t_idx > 0).view(nC, 1, 1), buf[key][(t_idx - 1).clamp(min=0)][:, idx],
                                       buf[key + "0"][idx].unsqueeze(0).expand(nC, -1, -1))
                h = stored("h", b0).reshape(nC * Bm, -1).clone(); z = stored("z", b0).reshape(nC * Bm, -1).clone()
                with torch.no_grad():                                                # burn-in (no grad)
                    for j in range(BI):
                        t_idx = b0 + j; valid = (t_idx < starts)                     # only chunks with a real burn-in step
                        ft, bt, gt, rt = f[t_idx].reshape(nC * Bm, -1), body[t_idx].reshape(nC * Bm, -1), gut[t_idx].reshape(nC * Bm, -1), reset[t_idx].reshape(nC * Bm)
                        xt = errs[t_idx].reshape(nC * Bm, -1) if self.n_extra else None
                        keep = (~rt).float().unsqueeze(1)
                        h2, z2, _ = self.mode(ft, bt, gt, h * keep, z * keep, xt)
                        vm = valid.repeat_interleave(Bm).float().unsqueeze(1)
                        h = vm * h2 + (1 - vm) * h; z = vm * z2 + (1 - vm) * z
                logits_l, values_l, dlog_l, clog_l = [], [], [], []
                for j in range(C):                                                   # the chunk (grad)
                    t_idx = starts + j
                    ft, bt, gt, rt, et = (f[t_idx].reshape(nC * Bm, -1), body[t_idx].reshape(nC * Bm, -1),
                                          gut[t_idx].reshape(nC * Bm, -1), reset[t_idx].reshape(nC * Bm), eps[t_idx].reshape(nC * Bm, -1))
                    xt = errs[t_idx].reshape(nC * Bm, -1) if self.n_extra else None
                    keep = (~rt).float().unsqueeze(1)
                    h, z, _ = self.mode(ft, bt, gt, h * keep, z * keep, xt)
                    lg, v, lgd, lgc = self.actor(ft, bt, z + self.sigma * et, with_depth=True)
                    logits_l.append(lg.view(nC, Bm, -1)); values_l.append(v.view(nC, Bm))
                    if lgd is not None:
                        dlog_l.append(lgd.view(nC, Bm, -1))
                    if lgc is not None:
                        clog_l.append(lgc.view(nC, Bm, -1))
                logits = torch.stack(logits_l, 1).reshape(T, Bm, -1)                 # (C, nC, Bm, A) -> (T, Bm, A)
                values = torch.stack(values_l, 1).reshape(T, Bm)
                logp_all = F.log_softmax(logits, -1)
                logp = logp_all.gather(2, buf["actions"][:, idx].unsqueeze(2)).squeeze(2)
                entropy = -(logp_all.exp() * logp_all).sum(-1)
                old_logp = buf["logp"][:, idx]
                if dlog_l:                                    # joint action: move x next-step depth
                    ld_all = F.log_softmax(torch.stack(dlog_l, 1).reshape(T, Bm, -1), -1)
                    logp = logp + ld_all.gather(2, buf["dact"][:, idx].unsqueeze(2)).squeeze(2)
                    old_logp = old_logp + buf["logp_d"][:, idx]
                    entropy = entropy - (ld_all.exp() * ld_all).sum(-1)
                if clog_l:                                    # joint action: move x call
                    lc_all = F.log_softmax(torch.stack(clog_l, 1).reshape(T, Bm, -1), -1)
                    logp = logp + lc_all.gather(2, buf["cact"][:, idx].unsqueeze(2)).squeeze(2)
                    old_logp = old_logp + buf["logp_c"][:, idx]
                    entropy = entropy - (lc_all.exp() * lc_all).sum(-1)
                mk = mask[:, idx]; msum = mk.sum().clamp(min=1.0)
                ratio = torch.exp(logp - old_logp)
                a_mb = adv_n[:, idx]
                pg = -(torch.min(ratio * a_mb, torch.clamp(ratio, 1 - clip, 1 + clip) * a_mb) * mk).sum() / msum
                old_v = buf["values"][:, idx]; r_mb = ret[:, idx]
                v_clip = old_v + torch.clamp(values - old_v, -clip, clip)
                vl = (0.5 * torch.max((values - r_mb) ** 2, (v_clip - r_mb) ** 2) * mk).sum() / msum
                # per-env entropy pressure: weight each env's entropy by its own coefficient (ADR-E31)
                ec = ent_coef_v[idx].unsqueeze(0) if ent_coef_v is not None else None
                ent_w = (entropy * mk * ec).sum() / msum if ec is not None else (entropy * mk).sum() / msum
                ent = (entropy * mk).sum() / msum
                lb = self.body_model.loss(f[:-1].reshape(-1, f.shape[-1]), body[:-1].reshape(-1, BODY_DIM),
                                          buf["actions"][:-1, idx].reshape(-1), body[1:].reshape(-1, BODY_DIM),
                                          live_next[:, idx].reshape(-1))
                loss = pg + vc * vl - (ent_w if ent_coef_v is not None else float(ent_coef) * ent) + self.lambda_body * lb
                self.optimizer.zero_grad(); loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(self.parameters(), float(self.ppo["max_grad_norm"]))
                self.optimizer.step()
                with torch.no_grad():
                    kl = ((old_logp - logp) * mk).sum() / msum
                    cf = (((ratio - 1).abs() > clip).float() * mk).sum() / msum
                for k, v in (("policy_loss", pg), ("value_loss", vl), ("entropy", ent), ("body_loss", lb),
                             ("kl", kl), ("clipfrac", cf), ("grad_norm", gn)):
                    stats[k] += float(v.detach()) if torch.is_tensor(v) else float(v)
                n_mb += 1
        return {k: v / max(1, n_mb) for k, v in stats.items()}

    # ------------------------------------------------------------------ one update under the parent's knobs
    def update(self, world, ent_coef: float, lr_scale: float, gamma: float, eta_obj: float | None = None,
               w_damage: float | None = None) -> dict:
        B = self.B
        self.set_lr(lr_scale)
        if eta_obj is not None:                       # ADR-E29: belief-revision speed (per-env ok)
            self.grounding.eta_obj = (self._asvec(eta_obj, B).unsqueeze(1)
                                      if torch.is_tensor(eta_obj) else float(eta_obj))
        if w_damage is not None:                      # ADR-E30: what the child is trained to care about
            world.w_damage = (self._asvec(w_damage, B).cpu() if torch.is_tensor(w_damage) else float(w_damage))
        buf = self.rollout(world)
        gam_v = self._asvec(gamma, B) if torch.is_tensor(gamma) else float(gamma)
        adv, ret = self._gae(buf, gam_v, float(self.ppo["gae_lambda"]))
        stats = self._ppo_epochs(buf, adv, ret, ent_coef)
        if self.em_head is not None:
            stats.update(self._em_fit(buf))
        self.buf = buf
        m = buf["mask"]
        stats.update(level=float(-buf["Dtil"].mean()), deaths=int(buf["terminal"].sum()),
                     contacts=int(buf["contact"].sum()), novel_contacts=int(buf["novel"].sum()), ate=int(buf["ate"].sum()),
                     mean_life_at_death=float(buf["life_step"][buf["terminal"]].float().mean()) if buf["terminal"].any() else float("nan"),
                     eta_obj=float(torch.as_tensor(self.grounding.eta_obj).float().mean()),
                     flips=int(buf["meaning_switch"].sum()), gifts=int(buf["gift"].sum()),
                     unc_view=float(buf["errs"][..., 2].mean()) if self.grounding.uncertainty else 0.0,
                     knob_spread=float(ent_coef.std()) if torch.is_tensor(ent_coef) else 0.0, plan_depth=float(getattr(self, "_mean_depth", 1.0)), w_damage=float(torch.as_tensor(getattr(world, "w_damage", 0.0)).float().mean()),
                     z_mean=buf["z"].mean((0, 1)).tolist(), z_std=buf["z"].std((0, 1)).tolist(),
                     u_std=buf["u"].std((0, 1)).tolist(), frac_masked=float(1 - m.float().mean()))
        return stats

    # ------------------------------------------------------------------ sender path (math/03)
    def parent_input_per_env(self, K: int | None = None):
        """Per-environment z (B, z_dim) with a graph into a snapshot of the mode parameters (ADR-E31).
        Same construction as `parent_input` but WITHOUT the mean over envs, so the parent sees each
        child rather than the average of 256 children in different hidden worlds."""
        K = int(self.comm.get("bptt", 8)) if K is None else int(K)
        theta = OrderedDict((n, p.detach().clone().requires_grad_(True)) for n, p in self.mode.named_parameters())
        a = self.mode.ema
        if self.buf is None or K == 0:
            h = self.h.detach(); zprev = self.z.detach()
            u = torch.tanh(F.linear(h, theta["head.weight"], theta["head.bias"]))
            return ((1 - a) * zprev + a * u).cpu(), theta
        T = self.buf["actions"].shape[0]; K = min(K, T); k0 = T - K
        with torch.no_grad():
            pl = self.buf["planes"][k0:].reshape(K * self.B, *self.buf["planes"].shape[2:])
            Gs = self.buf["G_obj"][k0:].reshape(K * self.B, *self.buf["G_obj"].shape[2:])
            Us = self.buf["U"][k0:].reshape(K * self.B, -1)
            f = self.perception(self.grounding.encode(pl, Gs, Us)).view(K, self.B, -1)
        h = (self.buf["h"][k0 - 1] if k0 > 0 else self.buf["h0"]).detach()
        z = (self.buf["z"][k0 - 1] if k0 > 0 else self.buf["z0"]).detach()
        for j in range(K):
            t = k0 + j
            keep = (~self.buf["reset"][t]).float().unsqueeze(1)
            h, z = h * keep, z * keep
            xt = self.buf["errs"][t] if self.n_extra else None
            h, z, _ = functional_call(self.mode, theta, (f[j], self.buf["body"][t], self.buf["gut"][t], h, z, xt))
        return z.cpu(), theta

    def window_level_per_env(self) -> torch.Tensor:
        """Each environment's own level over the last rollout: -mean(Dtil) per env (ADR-E31)."""
        if self.buf is None:
            return torch.zeros(self.B)
        return (-self.buf["Dtil"].mean(0)).detach().cpu()

    def parent_input(self, K: int | None = None):
        """Batch-mean bottleneck z_bar (4,) with a graph into a snapshot of the mode parameters.
        Replays the last K stored steps of the rollout with the snapshot (truncated BPTT)."""
        K = int(self.comm.get("bptt", 8)) if K is None else int(K)
        theta = OrderedDict((n, p.detach().clone().requires_grad_(True)) for n, p in self.mode.named_parameters())
        a = self.mode.ema
        if self.buf is None or K == 0:
            h = self.h.detach(); zprev = self.z.detach()
            u = torch.tanh(F.linear(h, theta["head.weight"], theta["head.bias"]))
            z = (1 - a) * zprev + a * u
            return z.mean(0).cpu(), theta
        T = self.buf["actions"].shape[0]; K = min(K, T); k0 = T - K
        with torch.no_grad():
            pl = self.buf["planes"][k0:].reshape(K * self.B, *self.buf["planes"].shape[2:])
            Gs = self.buf["G_obj"][k0:].reshape(K * self.B, *self.buf["G_obj"].shape[2:])
            Us = self.buf["U"][k0:].reshape(K * self.B, -1)
            f = self.perception(self.grounding.encode(pl, Gs, Us)).view(K, self.B, -1)
        h = (self.buf["h"][k0 - 1] if k0 > 0 else self.buf["h0"]).detach()
        z = (self.buf["z"][k0 - 1] if k0 > 0 else self.buf["z0"]).detach()
        for j in range(K):
            t = k0 + j
            keep = (~self.buf["reset"][t]).float().unsqueeze(1)
            h, z = h * keep, z * keep
            xt = self.buf["errs"][t] if self.n_extra else None
            h, z, _ = functional_call(self.mode, theta, (f[j], self.buf["body"][t], self.buf["gut"][t], h, z, xt))
        return z.mean(0).cpu(), theta

    def apply_sender_grads(self, grads_list: list, coef: float) -> dict:
        """grads_list: list of dicts name -> grad tensor (from autograd.grad on a snapshot)."""
        self.sender_opt.zero_grad()
        total = 0.0
        for n, p in self.mode.named_parameters():
            g = None
            for gd in grads_list:
                if gd.get(n) is not None:
                    g = gd[n] if g is None else g + gd[n]
            if g is not None:
                p.grad = coef * g.to(p.device)
                total += float((p.grad ** 2).sum())
        gn = torch.nn.utils.clip_grad_norm_(self.mode.parameters(), 1.0)
        self.sender_opt.step()
        return dict(sender_grad_norm=float(gn))

    # ------------------------------------------------------------------ evaluation on a separate world
    @torch.no_grad()
    def evaluate(self, eval_world, n_rollouts: int = 2, greedy: bool = True, with_traces: bool = False, seed: int = 0,
                 keep_beliefs: bool = False) -> dict:
        """keep_beliefs=True lets the belief tables carry what this evaluation taught them (multi-visit
        probes B3/B6 measure exactly that); the default restores them so evaluation never leaks into training."""
        # the per-env beliefs are saved and restored too: before 2026-09-27 evaluation re-grounded the
        # TRAINING tables on the held-out world, so evaluation leaked into what each child knew
        saved = (self.obs, self.h.clone(), self.z.clone(), self.pending_reset.clone(), self.buf, self.grounding.state(),
                 self.next_depth.clone())
        carer, self.carer = self.carer, None          # evaluation is always the child ALONE (math/10 E4)
        watcher, self.watcher = self.watcher, None    # ... and with no parent watching (math/11 S4)
        self.attach(eval_world.reset(seed))
        levels, deaths, lives, tr = [], 0, [], []
        for _ in range(n_rollouts):
            buf = self.rollout(eval_world, greedy=greedy, with_traces=with_traces)
            levels.append(float(-buf["Dtil"].mean())); deaths += int(buf["terminal"].sum())
            lives.extend(buf["life_step"][buf["terminal"]].tolist())
            if with_traces:
                d = {k: buf[k].detach().cpu().numpy() for k in ("z", "u", "body", "Dtil", "k_food", "k_haz", "k_nut", "k_frag", "latent",
                                                               "contact", "ate", "rebirth", "terminal", "mask", "bm_err", "logits", "actions",
                                                               "G_obj", "errs", "action_id", "U", "k_inv", "meaning_switch", "gift")}
                for k in ("cact", "tend"):
                    if k in buf:
                        d[k] = buf[k].detach().cpu().numpy()
                pl = buf["planes"].detach().cpu().numpy()                       # (S,B,5,G,G) in {0,1}
                d["planes_packed"] = np.packbits(pl.reshape(pl.shape[0], pl.shape[1], -1).astype(np.uint8), axis=-1)
                d["planes_dim"] = np.array(pl.shape[2:])
                tr.append(d)
        self.obs, self.h, self.z, self.pending_reset, self.buf, g_state, self.next_depth = saved
        if not keep_beliefs:
            self.grounding.load(g_state)
        self.carer = carer
        self.watcher = watcher
        out = dict(level=float(np.mean(levels)), deaths=deaths,
                   mean_life=float(np.mean(lives)) if lives else float(self.T * n_rollouts))
        if with_traces:
            out["traces"] = {k: (tr[0][k] if k == "planes_dim" else np.concatenate([t[k] for t in tr], 0)) for k in tr[0]}
        return out


class ParentMind:
    """ADR-E43 (math/11). The grown child's OWN networks and belief tables, watching each child's scene as if
    it stood there with a healthy body; its affect z is its genuine reaction, shown to the child. Nothing in it
    is designed to be fear: z^P is whatever the parent's own life made of such scenes.
    shuffle=True gives each child SOME OTHER child's parent reaction (control: same marginal, no relation)."""
    def __init__(self, acfg: dict, world, snapshot, device="cpu", shuffle: bool = False, seed: int = 0):
        self.expr = str(acfg.get("social", {}).get("expr", "gut"))
        self.mind = ChildEmergent(acfg, world, seed=seed + 4242, rollout_len=1, device=device)
        self.mind.load(snapshot)
        self.B, self.device, self.shuffle = world.B, torch.device(device), bool(shuffle)
        self.h, self.z = self.mind.mode.initial_state(self.B, self.device)
        self.gen = torch.Generator().manual_seed(int(seed) + 17)
        self.perm = torch.randperm(self.B, generator=self.gen)

    def sides(self, planes):
        """(N, 8): for up, down, left, right of the child, sum over object planes present in that cell of the
        parent's own belief row (dEnergy, dDamage). Zero for empty / out-of-grid cells."""
        N, P, G, _ = planes.shape
        Gp = self.mind.grounding.G_obj.mean(0)[:, :2].to(planes.device)          # (P, 2) the parent's knowledge
        ag = planes[:, 0].flatten(1).argmax(1); ar, ac = ag // G, ag % G
        out = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            r, c = ar + dr, ac + dc
            ok = ((r >= 0) & (r < G) & (c >= 0) & (c < G)).float().unsqueeze(1)
            cell = planes[torch.arange(N, device=planes.device), 1:, r.clamp(0, G - 1), c.clamp(0, G - 1)]   # (N, P-1)
            out.append(ok * (cell @ Gp[1:]))
        return torch.cat(out, 1)

    @torch.no_grad()
    def react(self, planes, reset=None):
        m = self.mind
        if reset is not None and reset.any():
            keep = (~reset).float().unsqueeze(1).to(self.h.device)
            self.h = self.h * keep; self.z = self.z * keep
        body = torch.zeros(planes.shape[0], BODY_DIM, device=planes.device)
        body[:, 0] = 1.0                                              # a healthy body: the parent is not hurt
        f = m.perception(m.grounding.encode(planes, m.grounding.G_obj[:planes.shape[0]], m.grounding.U()[:planes.shape[0]]))
        gut = m.body_model.gut(f, body)
        extra = None
        if m.n_extra:
            cols = [torch.zeros(planes.shape[0], device=planes.device)] * 2
            if m.grounding.uncertainty:
                cols.append(m.grounding.unc_in_view(planes))
            extra = torch.stack(cols, 1) if m.grounding.n_scalars else torch.zeros(planes.shape[0], 0, device=planes.device)
            if m.n_social:                                            # the parent's own parent is not here
                extra = torch.cat([extra, torch.zeros(planes.shape[0], m.n_social, device=planes.device)], 1)
        self.h, self.z, _ = m.mode(f, body, gut, self.h, self.z, extra)
        if self.expr == "sides":
            out = self.sides(planes)
        else:
            out = gut if self.expr == "gut" else self.z                 # the somatic marker, or the affect
        return out[self.perm] if self.shuffle else out.clone()
