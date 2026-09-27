"""Torch-batched world. Same transition order and float32 operation order as reference.py.

Hot paths are vectorized over B on `device` (cpu / cuda / mps). Rare per-env paths (rebirth
layout, hazard placement on a regime flip) call the SAME helper functions as the reference on
CPU copies, so they are identical by construction. `last_draws` exposes the random slots consumed
at the last call so the reference can replay them (verification).
"""
from __future__ import annotations

import numpy as np
import torch

from ..config import (WorldConfig, N_SIDES, N_ACTIONS, N_PLANES, N_HAZ_MAX, BODY_DIM)
from .reference import (SLOTS, SLOTS2, GIFT_SLOT, uses_stream2, make_warmth_table, layout_from_uniforms,
                        apply_regime_hazards, DR, DC, AWAY_ACTION)


class BatchedWorld:
    def __init__(self, cfg: WorldConfig, num_envs: int, device: str = "cpu", seed: int = 0):
        self.cfg = cfg
        self.B = int(num_envs)
        self.G = cfg.grid
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))
        self.gen2 = torch.Generator(device=self.device)            # ADR-E38 second stream
        self.gen2.manual_seed(int(seed) + 7919)
        self.stream2 = uses_stream2(cfg)
        dev = self.device
        self.table = torch.from_numpy(make_warmth_table(cfg)).to(dev)
        self.DR = torch.from_numpy(DR).to(dev)
        self.DC = torch.from_numpy(DC).to(dev)
        self.AWAY = torch.from_numpy(AWAY_ACTION).to(dev)
        self._n_haz = torch.tensor([cfg.haz_n_safe, cfg.haz_n_dangerous], dtype=torch.long, device=dev)
        self._haz_move = torch.tensor([cfg.haz_move_safe, cfg.haz_move_dangerous], dtype=torch.float32, device=dev)
        self._spawn = torch.tensor([cfg.food_spawn_scarce, cfg.food_spawn_plentiful], dtype=torch.float32, device=dev)
        self._nut = torch.tensor([1.0, cfg.nutrition_poor], dtype=torch.float32, device=dev)
        self._frag = torch.tensor([1.0, cfg.fragility_high], dtype=torch.float32, device=dev)
        self.last_draws = None
        self.num_envs = self.B
        # what the child is trained to care about beyond energy; the parent may set it per update
        self.w_damage = float(cfg.penalty_weight) if cfg.pain_grounding in ("penalty", "both") else 0.0
        self.think_cost_units = 0.0   # extra energy-drain units the agent chose to spend thinking (P2)
        # ADR-E38 (math/06): per-env shaping set by the parent; zeros = the unshaped world
        self.gift_food_p = torch.zeros(self.B, dtype=torch.float32, device=dev)
        self.gift_haz_p = torch.zeros(self.B, dtype=torch.float32, device=dev)
        self.protect = torch.zeros(self.B, dtype=torch.float32, device=dev)
        self.obs_planes_shape = (N_PLANES, self.G, self.G)
        self.body_dim = BODY_DIM
        self.n_actions = N_ACTIONS

    # ---------------------------------------------------------------- state alloc
    def _alloc(self):
        B, G, dev = self.B, self.G, self.device
        self.walls = torch.zeros(B, G, G, dtype=torch.bool, device=dev)
        self.food = torch.zeros(B, G, G, dtype=torch.bool, device=dev)
        self.ar = torch.zeros(B, dtype=torch.long, device=dev); self.ac = torch.zeros(B, dtype=torch.long, device=dev)
        self.haz_pos = torch.full((B, N_HAZ_MAX, 2), -1, dtype=torch.long, device=dev)
        self.haz_active = torch.zeros(B, N_HAZ_MAX, dtype=torch.bool, device=dev)
        self.haz_novel = torch.zeros(B, N_HAZ_MAX, dtype=torch.bool, device=dev)
        self.e = torch.ones(B, dtype=torch.float32, device=dev)
        self.d = torch.zeros(B, N_SIDES, dtype=torch.float32, device=dev)
        self.skin = torch.zeros(B, N_SIDES, dtype=torch.float32, device=dev)
        self.last_action = torch.zeros(B, dtype=torch.long, device=dev)
        self.injured_side = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.reflex_timer = torch.zeros(B, dtype=torch.long, device=dev)
        self.life_step = torch.zeros(B, dtype=torch.long, device=dev)
        self.alive = torch.ones(B, dtype=torch.bool, device=dev)
        self.dead_counter = torch.zeros(B, dtype=torch.long, device=dev)
        self.k_food = torch.zeros(B, dtype=torch.long, device=dev); self.k_haz = torch.zeros(B, dtype=torch.long, device=dev)
        self.k_nut = torch.zeros(B, dtype=torch.long, device=dev); self.k_frag = torch.zeros(B, dtype=torch.long, device=dev)
        self.k_inv = torch.zeros(B, dtype=torch.long, device=dev)
        self.since_flip = torch.full((B,), 10 ** 9, dtype=torch.long, device=dev)   # oracle arm only (privileged)
        self.haz_gift = torch.zeros(B, N_HAZ_MAX, dtype=torch.bool, device=dev)
        self.gift_food = torch.zeros(B, G, G, dtype=torch.bool, device=dev)
        self._bidx = torch.arange(B, device=dev)

    # ---------------------------------------------------------------- reset
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.gen.manual_seed(int(seed))
            self.gen2.manual_seed(int(seed) + 7919)
        self._alloc()
        u = torch.rand(self.B, SLOTS.reset_total, generator=self.gen, device=self.device)
        self.last_draws = {"reset_u": u}
        ir = self.cfg.initial_regime
        if ir is not None:
            self.k_food[:] = int(ir[0]); self.k_haz[:] = int(ir[1])
            self.k_nut[:] = int(ir[2]) if len(ir) > 2 else 0; self.k_frag[:] = int(ir[3]) if len(ir) > 3 else 0
        elif not self.cfg.regimes_enabled:
            self.k_food[:] = 1; self.k_haz[:] = 0; self.k_nut[:] = 0; self.k_frag[:] = 0
        else:
            self.k_food = (u[:, SLOTS.reset_reg] < 0.5).long()
            self.k_haz = (u[:, SLOTS.reset_reg + 1] < 0.5).long()
            if self.cfg.latent_regimes:
                self.k_nut = (u[:, SLOTS.reset_reg + 2] < 0.5).long()
                self.k_frag = (u[:, SLOTS.reset_reg + 3] < 0.5).long()
        self._rebirth(self._bidx, u[:, SLOTS.reset_layout:SLOTS.reset_layout + 100])
        return self.observe(torch.zeros(self.B, SLOTS.n_normals, device=self.device))

    def _rebirth(self, idx: torch.Tensor, u_layout: torch.Tensor):
        """Vectorised rebirth (ADR-E32). Identical semantics to `layout_from_uniforms`: a stable argsort
        of 100 uniforms assigns, in order, walls -> agent -> hazards (regular then novel) -> food.
        The old version looped over dying envs in Python with numpy round-trips, which is the single
        largest source of host synchronisation and the reason the GPU world was slower than CPU."""
        cfg, G, dev = self.cfg, self.G, self.device
        n = idx.numel()
        if n == 0:
            return
        order = torch.argsort(u_layout, dim=1, stable=True)            # (n,100) cell indices
        nw, nf = int(cfg.n_walls), int(cfg.n_food_init)
        n_haz = torch.where(self.k_haz[idx] == 1,
                            torch.full((n,), int(cfg.haz_n_dangerous), device=dev, dtype=torch.long),
                            torch.full((n,), int(cfg.haz_n_safe), device=dev, dtype=torch.long))
        n_nov = int(cfg.n_novel)
        rows = torch.arange(n, device=dev)
        # walls: the first nw picks
        self.walls[idx] = False
        w_cells = order[:, :nw]                                         # (n,nw)
        wflat = self.walls[idx].reshape(n, -1); wflat.scatter_(1, w_cells, True)
        self.walls[idx] = wflat.view(n, G, G)
        # agent: pick nw
        a_cell = order[:, nw]
        self.ar[idx] = a_cell // G; self.ac[idx] = a_cell % G
        # hazards: picks nw+1 .. nw+n_haz+n_nov ; slot j active iff j < n_haz+n_nov ; novel iff j >= n_haz
        self.haz_active[idx] = False; self.haz_pos[idx] = -1; self.haz_novel[idx] = False
        self.haz_gift[idx] = False; self.gift_food[idx] = False
        tot = n_haz + n_nov
        for j in range(N_HAZ_MAX):
            live_j = j < tot                                            # (n,) bool
            cell = order[:, nw + 1 + j] if nw + 1 + j < order.shape[1] else order[:, -1]
            r, c = cell // G, cell % G
            hp = self.haz_pos[idx]; ha = self.haz_active[idx]; hn = self.haz_novel[idx]
            hp[:, j, 0] = torch.where(live_j, r, hp[:, j, 0]); hp[:, j, 1] = torch.where(live_j, c, hp[:, j, 1])
            ha[:, j] = live_j
            hn[:, j] = live_j & (j >= n_haz)
            self.haz_pos[idx] = hp; self.haz_active[idx] = ha; self.haz_novel[idx] = hn
        # food: the nf picks that follow the hazards (variable start per env -> gather)
        self.food[idx] = False
        fstart = nw + 1 + tot                                           # (n,)
        fidx = fstart.unsqueeze(1) + torch.arange(nf, device=dev).unsqueeze(0)
        f_cells = torch.gather(order, 1, fidx.clamp(max=order.shape[1] - 1))
        fflat = self.food[idx].reshape(n, -1); fflat.scatter_(1, f_cells, True)
        self.food[idx] = fflat.view(n, G, G)
        # body reset
        self.e[idx] = 1.0; self.d[idx] = 0.0; self.skin[idx] = 0.0
        self.last_action[idx] = 0; self.injured_side[idx] = -1; self.reflex_timer[idx] = 0
        self.life_step[idx] = 0; self.alive[idx] = True

    # ---------------------------------------------------------------- helpers
    def _haz_occ(self) -> torch.Tensor:
        occ = torch.zeros(self.B, self.G, self.G, dtype=torch.bool, device=self.device)
        act = self.haz_active
        if act.any():
            b = self._bidx.unsqueeze(1).expand(-1, N_HAZ_MAX)[act]
            r = self.haz_pos[:, :, 0][act]; c = self.haz_pos[:, :, 1][act]
            occ[b, r, c] = True
        return occ

    def _haz_index_at(self, r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        match = self.haz_active & (self.haz_pos[:, :, 0] == r.unsqueeze(1)) & (self.haz_pos[:, :, 1] == c.unsqueeze(1))
        has = match.any(1)
        first = torch.argmax(match.long(), dim=1)
        return torch.where(has, first, torch.full_like(first, -1))

    def _in_bounds(self, r, c):
        return (r >= 0) & (r < self.G) & (c >= 0) & (c < self.G)

    def _cell(self, plane: torch.Tensor, r: torch.Tensor, c: torch.Tensor, default=False):
        ib = self._in_bounds(r, c)
        rr = r.clamp(0, self.G - 1); cc = c.clamp(0, self.G - 1)
        v = plane[self._bidx, rr, cc]
        return torch.where(ib, v, torch.full_like(v, default))

    def _empty_mask(self) -> torch.Tensor:
        empty = ~self.walls & ~self.food & ~self._haz_occ()
        empty[self._bidx, self.ar, self.ac] = False
        return empty

    def _injure(self, mask: torch.Tensor, k: torch.Tensor, novel: torch.Tensor):
        if not mask.any():
            return
        b = torch.nonzero(mask).squeeze(1)
        kk = k[b]
        inten = torch.where(novel[b], torch.full_like(self.skin[b, 0], self.cfg.skin_novel),
                            torch.full_like(self.skin[b, 0], self.cfg.skin_hazard))
        self.skin[b, kk] = inten
        if self.cfg.vulnerability:
            iota = float(self.cfg.injury_per_contact) * self._frag[self.k_frag[b]]
            if self.cfg.shaping:                                   # protection (ADR-E38)
                iota = iota * (1.0 - self.protect[b])
            self.d[b, kk] = torch.minimum(torch.ones_like(inten), self.d[b, kk] + iota)
        self.injured_side[b] = kk
        self.reflex_timer[b] = self.cfg.reflex_steps if self.cfg.reflex_enabled else 0
        self._injury_this_step[b] = True
        self._novel_contact[b] |= novel[b]

    # ---------------------------------------------------------------- step
    def step(self, actions: torch.Tensor):
        cfg, B, G, dev = self.cfg, self.B, self.G, self.device
        actions = actions.to(dev, torch.long)
        u = torch.rand(B, SLOTS.total, generator=self.gen, device=dev)
        n = torch.randn(B, SLOTS.n_normals, generator=self.gen, device=dev)
        self.last_draws = {"u": u, "n": n}
        u2 = None
        if self.stream2:
            u2 = torch.rand(B, SLOTS2.total, generator=self.gen2, device=dev)
            self.last_draws["u2"] = u2
        q_inv = float(cfg.inv_switch_prob)
        zb = lambda: torch.zeros(B, dtype=torch.bool, device=dev)
        info = dict(alive_before=self.alive.clone(), terminal=zb(), truncated=zb(), mask=torch.ones(B, dtype=torch.bool, device=dev),
                    rebirth=zb(), injured_side=torch.full((B,), -1, dtype=torch.long, device=dev),
                    ate=zb(), guarded=zb(), hazard_contact=zb(), novel_contact=zb(), moved=zb(), failed_move=zb(), reflexed=zb(),
                    D_before=torch.zeros(B, device=dev), D_after=torch.zeros(B, device=dev),
                    k_food=self.k_food.clone(), k_haz=self.k_haz.clone(), k_nut=self.k_nut.clone(), k_frag=self.k_frag.clone(),
                    latent_switch=zb(), life_step=self.life_step.clone(), n_food=self.food.flatten(1).sum(1),
                    k_inv=self.k_inv.clone(), meaning_switch=zb(), gift_food=zb(), gift_haz=zb())
        reward = torch.zeros(B, dtype=torch.float32, device=dev)
        q = float(cfg.switch_prob)

        # ---- dead-time handling (envs not alive) ----
        dead = ~self.alive
        live = self.alive.clone()
        if dead.any():
            if cfg.regimes_enabled:                     # the world keeps turning while dead
                self.k_food = torch.where(dead & (u[:, SLOTS.reg] < q), 1 - self.k_food, self.k_food)
                self.k_haz = torch.where(dead & (u[:, SLOTS.reg + 1] < q), 1 - self.k_haz, self.k_haz)
                if cfg.latent_regimes:
                    f2 = dead & (u[:, SLOTS.reg + 2] < q); f3 = dead & (u[:, SLOTS.reg + 3] < q)
                    self.k_nut = torch.where(f2, 1 - self.k_nut, self.k_nut); self.k_frag = torch.where(f3, 1 - self.k_frag, self.k_frag)
                    info["latent_switch"] |= f2 | f3
                for key, val in (("k_food", self.k_food), ("k_haz", self.k_haz), ("k_nut", self.k_nut), ("k_frag", self.k_frag)):
                    info[key] = torch.where(dead, val, info[key])
            if q_inv > 0:                                   # the meaning of things keeps changing too
                fi = dead & (u2[:, SLOTS2.inv] < q_inv)
                self.k_inv = torch.where(fi, 1 - self.k_inv, self.k_inv)
                info["meaning_switch"] |= fi
                info["k_inv"] = torch.where(dead, self.k_inv, info["k_inv"])
            self.dead_counter[dead] -= 1
            info["mask"][dead] = False
            reborn_now = dead & (self.dead_counter == 0)
            if reborn_now.any():
                idx = torch.nonzero(reborn_now).squeeze(1)
                self._rebirth(idx, u[idx, SLOTS.layout:SLOTS.layout + 100])
                info["rebirth"][idx] = True
                info["life_step"][idx] = 0

        if live.any():
            D_before_t = self._drive_true(self.e)                    # metric
            D_before_r = self._drive_train(self.e, self.d)             # training reward
            info["D_before"] = torch.where(live, D_before_t, torch.zeros_like(D_before_t))
            self._injury_this_step = zb()
            self._novel_contact = zb()
            self.skin[live] = 0.0
            bidx = self._bidx

            # 1. reflex
            a = actions.clone()
            refl = live & (self.reflex_timer > 0) & (self.injured_side >= 0)
            if refl.any():
                away = self.AWAY[self.injured_side.clamp(min=0)]
                k = away - 1
                tr = self.ar + self.DR[k]; tc = self.ac + self.DC[k]
                free = self._in_bounds(tr, tc) & ~self._cell(self.walls, tr, tc, True) & (self._haz_index_at(tr, tc) < 0)
                a = torch.where(refl, torch.where(free, away, torch.zeros_like(away)), a)
                self.reflex_timer[refl] -= 1
                info["reflexed"] |= refl
            executed = a.clone()

            # 2. movement attempt
            mv = live & (a != 0)
            k = (a - 1).clamp(min=0)
            dk = self.d[bidx, k]
            fail = mv & (u[:, SLOTS.move] < float(cfg.move_fail_at_full) * dk)
            info["failed_move"] |= fail
            att = mv & ~fail
            tr = self.ar + self.DR[k]; tc = self.ac + self.DC[k]
            oob_or_wall = ~self._in_bounds(tr, tc) | self._cell(self.walls, tr, tc, True)
            bump = att & oob_or_wall
            self.skin[bump, k[bump]] = float(cfg.skin_wall)
            hi = self._haz_index_at(tr, tc)
            inv_v = (self.k_inv == 1) | (cfg.mu_variant == "inverted")   # ADR-E33 / E38, per env
            hazcontact = att & ~oob_or_wall & (hi >= 0)
            hazhit = hazcontact & ~inv_v
            if hazhit.any():
                nov = self.haz_novel[bidx, hi.clamp(min=0)]
                self._injure(hazhit, k, nov)
                info["hazard_contact"] |= hazhit
            hazfeed = hazcontact & inv_v
            if hazfeed.any():                                       # hazards now feed
                gain_h = float(cfg.food) * self._nut[self.k_nut[hazfeed]]
                self.e[hazfeed] = torch.minimum(torch.ones_like(self.e[hazfeed]), self.e[hazfeed] + gain_h)
                self.skin[hazfeed, k[hazfeed]] = float(cfg.skin_hazard)
                info["ate"] |= hazfeed
            go = att & ~oob_or_wall & (hi < 0)
            if go.any():
                onfood = go & self._cell(self.food, tr, tc, False)
                badfood = onfood & (inv_v | (cfg.mu_variant == "poison"))   # poison: food injures, hazards still do
                if badfood.any():                                   # food now injures
                    self.food[badfood, tr[badfood], tc[badfood]] = False
                    self.gift_food[badfood, tr[badfood], tc[badfood]] = False
                    self._injure(badfood, k, torch.zeros_like(badfood))
                    info["hazard_contact"] |= badfood
                    onfood = onfood & ~badfood
                if onfood.any():
                    self.food[onfood, tr[onfood], tc[onfood]] = False
                    self.gift_food[onfood, tr[onfood], tc[onfood]] = False
                    gain = float(cfg.food) * self._nut[self.k_nut[onfood]]
                    # guarded: the food cell is 4-adjacent to an active hazard (before hazards move)
                    dist = (self.haz_pos[:, :, 0] - tr.unsqueeze(1)).abs() + (self.haz_pos[:, :, 1] - tc.unsqueeze(1)).abs()
                    guarded = (self.haz_active & (dist == 1)).any(1)
                    g_on = guarded[onfood]
                    gain = torch.where(g_on, gain * float(cfg.guarded_food_mult), gain)
                    info["guarded"] |= onfood & guarded
                    self.e[onfood] = torch.minimum(torch.ones_like(self.e[onfood]), self.e[onfood] + gain)
                    self.skin[onfood, k[onfood]] = float(cfg.skin_food)
                    info["ate"] |= onfood
                self.ar = torch.where(go, tr, self.ar); self.ac = torch.where(go, tc, self.ac)
                info["moved"] |= go

            # 3. moving hazards, sequential over slots
            m = self._haz_move[self.k_haz]
            for i in range(N_HAZ_MAX):
                mvh = live & self.haz_active[:, i] & ~self.haz_gift[:, i] & (u[:, SLOTS.haz_move + i] < m)
                if not mvh.any():
                    continue
                hr = self.haz_pos[:, i, 0]; hc = self.haz_pos[:, i, 1]
                free = torch.zeros(B, N_SIDES, dtype=torch.bool, device=dev)
                occ = self._haz_occ()
                for kk in range(N_SIDES):
                    r = hr + int(DR[kk]); c = hc + int(DC[kk])
                    free[:, kk] = (self._in_bounds(r, c) & ~self._cell(self.walls, r, c, True)
                                   & ~self._cell(self.food, r, c, True) & ~self._cell(occ, r, c, True))
                n_free = free.sum(1)
                mvh = mvh & (n_free > 0)
                if not mvh.any():
                    continue
                idx = torch.floor(u[:, SLOTS.haz_dir + i] * n_free.float()).long()
                idx = torch.minimum(idx, (n_free - 1).clamp(min=0))
                cum = free.long().cumsum(1) - 1
                pick = free & (cum == idx.unsqueeze(1))
                kk = torch.argmax(pick.long(), dim=1)
                r = hr + self.DR[kk]; c = hc + self.DC[kk]
                onagent = mvh & (r == self.ar) & (c == self.ac)
                if onagent.any():
                    side = torch.where(r == self.ar - 1, 0, torch.where(r == self.ar + 1, 1, torch.where(c == self.ac - 1, 2, 3)))
                    self._injure(onagent, side, self.haz_novel[:, i])
                    info["hazard_contact"] |= onagent
                mvto = mvh & ~onagent
                self.haz_pos[mvto, i, 0] = r[mvto]; self.haz_pos[mvto, i, 1] = c[mvto]

            # 4. energy (moving costs more than resting, ADR-E22)
            mc = torch.where(executed != 0, torch.full_like(self.e, float(cfg.move_cost_mult)), torch.ones_like(self.e))
            if cfg.vulnerability:
                s = (self.d[:, 0] + self.d[:, 1]) + (self.d[:, 2] + self.d[:, 3])
                tcu = self.think_cost_units                       # float, or (B,) per-child thinking cost
                tcu = tcu.to(self.device, torch.float32) if torch.is_tensor(tcu) else float(tcu)
                drain = float(cfg.drain) * (mc + tcu) * (1.0 + float(cfg.drain_damage_mult) * s)
                e_new = torch.maximum(torch.zeros_like(self.e), self.e - drain)
            else:
                e_new = torch.maximum(torch.full_like(self.e, float(cfg.energy_floor_no_vuln)), self.e - float(cfg.drain) * mc)
            self.e = torch.where(live, e_new, self.e)

            # 5. healing
            heal = live & (executed == 0) & ~self._injury_this_step
            if heal.any():
                self.d[heal] = torch.maximum(torch.zeros_like(self.d[heal]), self.d[heal] - float(cfg.heal_per_rest_step))

            # 6. food spawn (row-major order, capped)
            s_spawn = self._spawn[self.k_food]
            empty_m = self._empty_mask()
            if cfg.mu_variant == "fire_cooks":                      # ADR-E33
                occ = self._haz_occ()
                near = torch.zeros_like(occ)
                near[:, 1:, :] |= occ[:, :-1, :]; near[:, :-1, :] |= occ[:, 1:, :]
                near[:, :, 1:] |= occ[:, :, :-1]; near[:, :, :-1] |= occ[:, :, 1:]
                empty_m = empty_m & near
            empty = empty_m.flatten(1)
            cand = empty & (u[:, SLOTS.spawn:SLOTS.spawn + cfg.n_cells] < s_spawn.unsqueeze(1)) & live.unsqueeze(1)
            n_food = self.food.flatten(1).sum(1)
            cum = cand.long().cumsum(1)
            allow = cand & ((n_food.unsqueeze(1) + cum) <= cfg.max_food)
            if allow.any():
                self.food |= allow.view(B, G, G)

            # 6b. the parent's gifts (ADR-E38, math/06)
            if cfg.shaping:
                n_food2 = self.food.flatten(1).sum(1)
                fg = live & (u2[:, SLOTS2.food_gift] < self.gift_food_p) & (n_food2 < cfg.max_food)
                if fg.any():
                    r, c, ok = self._pick_adjacent(fg, u2[:, SLOTS2.food_dir])
                    b_ = torch.nonzero(ok).squeeze(1)
                    self.food[b_, r[b_], c[b_]] = True; self.gift_food[b_, r[b_], c[b_]] = True
                    info["gift_food"] |= ok
                hg = live & (u2[:, SLOTS2.haz_gift] < self.gift_haz_p) & ~self.haz_active[:, GIFT_SLOT]
                if hg.any():
                    r, c, ok = self._pick_adjacent(hg, u2[:, SLOTS2.haz_dir])
                    b_ = torch.nonzero(ok).squeeze(1)
                    self.haz_pos[b_, GIFT_SLOT, 0] = r[b_]; self.haz_pos[b_, GIFT_SLOT, 1] = c[b_]
                    self.haz_active[b_, GIFT_SLOT] = True; self.haz_novel[b_, GIFT_SLOT] = False
                    self.haz_gift[b_, GIFT_SLOT] = True
                    info["gift_haz"] |= ok

            # 7. regime
            if cfg.regimes_enabled:
                flip_f = live & (u[:, SLOTS.reg] < q)
                self.k_food = torch.where(flip_f, 1 - self.k_food, self.k_food)
                flip_h = live & (u[:, SLOTS.reg + 1] < q)
                if flip_h.any():
                    self.k_haz = torch.where(flip_h, 1 - self.k_haz, self.k_haz)
                    empty_all = self._empty_mask()
                    k_haz_cpu = self.k_haz.detach().cpu()
                    for b in torch.nonzero(flip_h).squeeze(1).tolist():
                        hp = self.haz_pos[b].detach().cpu().numpy().copy(); ha = self.haz_active[b].detach().cpu().numpy().copy()
                        hn = self.haz_novel[b].detach().cpu().numpy().copy()
                        n_target = int(self.cfg.haz_n_dangerous if int(k_haz_cpu[b]) else self.cfg.haz_n_safe)
                        apply_regime_hazards(hp, ha, hn, u[b, SLOTS.place:SLOTS.place + 100].detach().cpu().numpy(),
                                             empty_all[b].detach().cpu().numpy(), n_target)
                        self.haz_pos[b] = torch.from_numpy(hp).to(dev); self.haz_active[b] = torch.from_numpy(ha).to(dev)
                        self.haz_novel[b] = torch.from_numpy(hn).to(dev)
                    self.haz_gift &= self.haz_active
                if cfg.latent_regimes:
                    f2 = live & (u[:, SLOTS.reg + 2] < q); f3 = live & (u[:, SLOTS.reg + 3] < q)
                    self.k_nut = torch.where(f2, 1 - self.k_nut, self.k_nut); self.k_frag = torch.where(f3, 1 - self.k_frag, self.k_frag)
                    info["latent_switch"] |= f2 | f3
            if q_inv > 0:
                fi = live & (u2[:, SLOTS2.inv] < q_inv)
                self.k_inv = torch.where(fi, 1 - self.k_inv, self.k_inv)
                info["meaning_switch"] |= fi
                info["k_inv"] = torch.where(live, self.k_inv, info["k_inv"])

            # 8. death
            self.life_step[live] += 1
            self.last_action = torch.where(live, executed, self.last_action)
            info["injured_side"] = torch.where(live & self._injury_this_step, self.injured_side, torch.full_like(self.injured_side, -1))
            info["novel_contact"] = live & self._novel_contact
            for key, val in (("k_food", self.k_food), ("k_haz", self.k_haz), ("k_nut", self.k_nut), ("k_frag", self.k_frag)):
                info[key] = torch.where(live, val, info[key])
            if cfg.vulnerability:
                died = live & ((self.e <= 0.0) | (self.d.max(1).values >= 1.0))
            else:
                died = zb()
            D_after_t = torch.where(died, self._drive_death_true(), self._drive_true(self.e))
            D_after_r = torch.where(died, self._drive_death_train(self.d), self._drive_train(self.e, self.d))
            info["D_after"] = torch.where(live, D_after_t, torch.zeros_like(D_after_t))
            info["life_step"] = torch.where(live, self.life_step, info["life_step"])
            reward = torch.where(live, D_before_r - D_after_r, reward)
            if died.any():
                self.alive[died] = False
                self.dead_counter[died] = cfg.dead_time
                info["terminal"] |= died

            # 10. truncation
            trunc = live & ~died & (self.life_step >= cfg.life_truncation)
            if trunc.any():
                planes_f, body_f = self.observe(n)
                info["truncated"] |= trunc
                info["final_obs"] = (planes_f, body_f)
                idx = torch.nonzero(trunc).squeeze(1)
                self._rebirth(idx, u[idx, SLOTS.layout:SLOTS.layout + 100])
                info["rebirth"][idx] = True
                n = n.clone(); n[idx] = 0.0

        if q_inv > 0:
            self.since_flip = torch.where(info["meaning_switch"], torch.zeros_like(self.since_flip), self.since_flip + 1)
        planes, body = self.observe(n)
        dead_now = ~self.alive
        if dead_now.any():
            planes[dead_now] = 0.0; body[dead_now] = 0.0
        return (planes, body), reward, info

    # ---------------------------------------------------------------- shaping (ADR-E38)
    def _pick_adjacent(self, want: torch.Tensor, u_dir: torch.Tensor):
        """Free 4-neighbours of the agent in side order up, down, left, right (as reference.adjacent_free);
        pick floor(u * n_free). Returns (r, c, ok)."""
        empty = self._empty_mask()
        free = torch.zeros(self.B, N_SIDES, dtype=torch.bool, device=self.device)
        for kk in range(N_SIDES):
            r = self.ar + int(DR[kk]); c = self.ac + int(DC[kk])
            free[:, kk] = self._cell(empty, r, c, False)
        n_free = free.sum(1)
        ok = want & (n_free > 0)
        idx = torch.minimum(torch.floor(u_dir * n_free.float()).long(), (n_free - 1).clamp(min=0))
        cum = free.long().cumsum(1) - 1
        kk = torch.argmax((free & (cum == idx.unsqueeze(1))).long(), dim=1)
        return self.ar + self.DR[kk], self.ac + self.DC[kk], ok

    def apply_tend(self, mask, kf: float, kh: float):
        """ADR-E42 (math/10): a caregiver feeds (+kf energy) and soothes (-kh damage per side) the tended,
        living children. Returns (relief in the child's training drive, relief in energy drive + damage^2),
        both per env and >= 0; zero where not tended."""
        m = torch.as_tensor(mask, dtype=torch.bool).to(self.device) & self.alive
        if not m.any():
            z = torch.zeros(self.B, device=self.device); return z, z.clone()
        e0, d0 = self.e.clone(), self.d.clone()
        self.e = torch.where(m, torch.minimum(torch.ones_like(self.e), self.e + float(kf)), self.e)
        self.d = torch.where(m.unsqueeze(1), torch.clamp(self.d - float(kh), min=0.0), self.d)
        rc = self._drive_train(e0, d0) - self._drive_train(self.e, self.d)
        rp = (self._drive_true(e0) + self._damage_sq(d0)) - (self._drive_true(self.e) + self._damage_sq(self.d))
        return torch.where(m, rc, torch.zeros_like(rc)), torch.where(m, rp, torch.zeros_like(rp))

    def set_shaping(self, food_p=None, haz_p=None, protect=None):
        """Per-env (B,) tensors or floats. Requires cfg.shaping (the draws must exist)."""
        assert self.cfg.shaping, "set_shaping needs world.shaping: true"
        for name, v in (("gift_food_p", food_p), ("gift_haz_p", haz_p), ("protect", protect)):
            if v is None:
                continue
            t = torch.as_tensor(v, dtype=torch.float32).to(self.device)
            setattr(self, name, t.expand(self.B).clone() if t.dim() == 0 else t.reshape(self.B).clone())

    def clear_gifts(self):
        """End of a lesson (math/06 Prop 3): gifted objects still in the world are removed, so the
        test phase sees the world the child would have had anyway."""
        self.food &= ~self.gift_food
        self.gift_food[:] = False
        g = self.haz_gift[:, GIFT_SLOT]
        self.haz_active[:, GIFT_SLOT] &= ~g
        self.haz_pos[g, GIFT_SLOT] = -1
        self.haz_gift[:] = False

    # ---------------------------------------------------------------- drives
    # ADR-E30. TWO drives, deliberately separated:
    #   _drive_true  = the TRUE task drive (energy only). This is the METRIC, always, for every arm.
    #   _drive_train = what the child is trained on: true + w_damage * damage^2.
    # `w_damage` is the parent's lever (what the child currently cares about). Scoring every arm on
    # the true drive is what stops a parent inflating its own score by changing the objective
    # (the original line's ADR-006). Before this change `_drive` served both roles, so the
    # `penalty_grounding` arm of sweep 3 was scored on a different ruler than the others.
    def _damage_sq(self, d):
        return (d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]) + (d[:, 2] * d[:, 2] + d[:, 3] * d[:, 3])

    def _drive_true(self, e):
        return (1.0 - e) * (1.0 - e)

    def _drive_train(self, e, d):
        w = self.w_damage if torch.is_tensor(self.w_damage) else float(self.w_damage)
        if torch.is_tensor(w):
            w = w.to(e.device, e.dtype).reshape(-1)
        return self._drive_true(e) + w * self._damage_sq(d)

    def _drive_death_true(self):
        return torch.ones(self.B, dtype=torch.float32, device=self.device)

    def _drive_death_train(self, d):
        w = self.w_damage if torch.is_tensor(self.w_damage) else float(self.w_damage)
        if torch.is_tensor(w):
            w = w.to(d.device, d.dtype).reshape(-1)
        return self._drive_death_true() + w * self._damage_sq(d)

    # ---------------------------------------------------------------- observation
    def _warmth(self) -> torch.Tensor:
        B, R, dev = self.B, self.cfg.warmth_radius, self.device
        w = torch.zeros(B, N_SIDES, dtype=torch.float32, device=dev)
        zf = torch.zeros(B, device=dev)
        for i in range(N_HAZ_MAX):
            act = self.haz_active[:, i].clone()
            if not self.cfg.novel_emits_warmth:
                act &= ~self.haz_novel[:, i]
            if not act.any():
                continue
            dr = self.haz_pos[:, i, 0] - self.ar; dc = self.haz_pos[:, i, 1] - self.ac
            dist = dr.abs() + dc.abs()
            ok = act & (dist >= 1) & (dist <= R)
            v = torch.where(ok, self.table[dist.clamp(0, R)], zf)
            adr, adc = dr.abs(), dc.abs()
            w[:, 0] = torch.maximum(w[:, 0], torch.where(ok & (dr < 0) & (adr >= adc), v, zf))
            w[:, 1] = torch.maximum(w[:, 1], torch.where(ok & (dr > 0) & (adr >= adc), v, zf))
            w[:, 2] = torch.maximum(w[:, 2], torch.where(ok & (dc < 0) & (adc >= adr), v, zf))
            w[:, 3] = torch.maximum(w[:, 3], torch.where(ok & (dc > 0) & (adc >= adr), v, zf))
        return w

    def observe(self, n: torch.Tensor):
        cfg, B, G, dev = self.cfg, self.B, self.G, self.device
        planes = torch.zeros(B, N_PLANES, G, G, dtype=torch.float32, device=dev)
        bidx = self._bidx
        planes[bidx, 0, self.ar, self.ac] = 1.0
        planes[:, 1] = self.food.float()
        act = self.haz_active
        if act.any():
            bb = bidx.unsqueeze(1).expand(-1, N_HAZ_MAX)[act]
            pl = torch.where(self.haz_novel[act], torch.full_like(bb, 4), torch.full_like(bb, 2))
            planes[bb, pl, self.haz_pos[:, :, 0][act], self.haz_pos[:, :, 1][act]] = 1.0
        planes[:, 3] = self.walls.float()
        body = torch.zeros(B, BODY_DIM, dtype=torch.float32, device=dev)
        body[:, 0] = self.e
        body[:, 1:5] = self.d
        sig = float(cfg.sensor_noise_per_unit)
        scale = sig * self.d
        skin = (self.skin + scale * n[:, :N_SIDES]).clamp(0.0, 1.0)
        warmth = (self._warmth() + scale * n[:, N_SIDES:2 * N_SIDES]).clamp(0.0, 1.0)
        body[:, 5:9] = skin
        body[:, 9:13] = warmth
        body[bidx, 13 + self.last_action] = 1.0
        return planes, body

    # ---------------------------------------------------------------- snapshot (verification)
    def state(self, b: int) -> dict:
        c = lambda t: t.detach().cpu()
        return dict(walls=c(self.walls[b]).numpy().copy(), food=c(self.food[b]).numpy().copy(),
                    ar=int(self.ar[b]), ac=int(self.ac[b]),
                    haz_pos=c(self.haz_pos[b]).numpy().copy(), haz_active=c(self.haz_active[b]).numpy().copy(), haz_novel=c(self.haz_novel[b]).numpy().copy(),
                    e=np.float32(self.e[b].item()), d=c(self.d[b]).numpy().copy(), skin=c(self.skin[b]).numpy().copy(),
                    last_action=int(self.last_action[b]), injured_side=int(self.injured_side[b]),
                    reflex_timer=int(self.reflex_timer[b]), life_step=int(self.life_step[b]),
                    alive=bool(self.alive[b]), dead_counter=int(self.dead_counter[b]),
                    k_food=int(self.k_food[b]), k_haz=int(self.k_haz[b]), k_nut=int(self.k_nut[b]), k_frag=int(self.k_frag[b]),
                    k_inv=int(self.k_inv[b]), haz_gift=c(self.haz_gift[b]).numpy().copy(), gift_food=c(self.gift_food[b]).numpy().copy())
