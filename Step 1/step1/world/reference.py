"""Pure-Python single-env reference world. This is the ground truth.

Every random number the world consumes comes from a fixed set of SLOTS drawn every step
in a fixed order (whether or not the step uses them), so the torch-batched world can be
verified bit-exact against this one by feeding it the same draws.

Transition order is IDEA.md §3.3. All floating arithmetic is float32 with the same
operation order as batched.py; any change here must be mirrored there.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ..config import (WorldConfig, N_SIDES, N_ACTIONS, N_PLANES, N_HAZ_MAX,
                      N_BODY_SENSORS, BODY_DIM)

f32 = np.float32

# side k: 0 up, 1 down, 2 left, 3 right ; move action a = k + 1
DR = np.array([-1, 1, 0, 0], dtype=np.int64)
DC = np.array([0, 0, -1, 1], dtype=np.int64)
AWAY_ACTION = np.array([2, 1, 4, 3], dtype=np.int64)   # injured on side k -> move away


@dataclass(frozen=True)
class Slots:
    """Offsets into the per-step uniform draw vector. Shared by both implementations."""
    move: int = 0
    haz_move: int = 1
    haz_dir: int = 1 + N_HAZ_MAX
    spawn: int = 1 + 2 * N_HAZ_MAX
    reg: int = 1 + 2 * N_HAZ_MAX + 100      # 4 regime chains: food, haz, nutrition, fragility
    place: int = 1 + 2 * N_HAZ_MAX + 104
    layout: int = 1 + 2 * N_HAZ_MAX + 204
    total: int = 1 + 2 * N_HAZ_MAX + 304
    n_normals: int = 2 * N_SIDES            # skin noise (4) + warmth noise (4)
    reset_layout: int = 0                   # reset draws: layout(100) + reg(4)
    reset_reg: int = 100
    reset_total: int = 104


SLOTS = Slots()


@dataclass(frozen=True)
class Slots2:
    """Second uniform stream (ADR-E38), drawn only when meaning flips or shaping are enabled, so the
    main stream is untouched and every earlier configuration stays bit-identical."""
    inv: int = 0          # meaning-regime flip
    food_gift: int = 1    # food gift trigger
    food_dir: int = 2     # which free adjacent cell
    haz_gift: int = 3     # hazard gift trigger
    haz_dir: int = 4
    total: int = 5


SLOTS2 = Slots2()
GIFT_SLOT = N_HAZ_MAX - 1   # the hazard gift lives in the last slot (the novel slot; n_novel = 0 in training)


def uses_stream2(cfg: WorldConfig) -> bool:
    return bool(cfg.shaping) or float(cfg.inv_switch_prob) > 0.0


def adjacent_free(empty: np.ndarray, ar: int, ac: int, G: int):
    """Free 4-neighbours of (ar,ac) in side order up, down, left, right. Shared by both worlds."""
    out = []
    for k in range(N_SIDES):
        r, c = ar + int(DR[k]), ac + int(DC[k])
        if 0 <= r < G and 0 <= c < G and empty[r, c]:
            out.append((r, c))
    return out


def make_warmth_table(cfg: WorldConfig) -> np.ndarray:
    """table[dist] for dist in 0..R; 0 at dist 0 and beyond R. Shared array -> identical."""
    t = np.zeros(cfg.warmth_radius + 1, dtype=f32)
    for dist in range(1, cfg.warmth_radius + 1):
        t[dist] = f32(np.exp(-(dist - 1) / cfg.warmth_tau))
    return t


# ----------------------------------------------------------------------------------
# shared helpers (used by the batched world on its rare per-env paths, so the logic is
# identical by construction)
# ----------------------------------------------------------------------------------

def layout_from_uniforms(u_layout: np.ndarray, cfg: WorldConfig, n_haz: int):
    """Stable argsort of 100 uniforms -> walls, agent, hazards, food."""
    G = cfg.grid
    order = np.argsort(u_layout, kind="stable")
    walls = np.zeros((G, G), dtype=bool)
    food = np.zeros((G, G), dtype=bool)
    i = 0
    for _ in range(cfg.n_walls):
        r, c = divmod(int(order[i]), G); walls[r, c] = True; i += 1
    ar, ac = divmod(int(order[i]), G); i += 1
    haz_pos = np.full((N_HAZ_MAX, 2), -1, dtype=np.int64)
    haz_active = np.zeros(N_HAZ_MAX, dtype=bool)
    haz_novel = np.zeros(N_HAZ_MAX, dtype=bool)
    for j in range(n_haz + cfg.n_novel):
        r, c = divmod(int(order[i]), G); haz_pos[j] = (r, c); haz_active[j] = True; i += 1
        if j >= n_haz:
            haz_novel[j] = True
    for _ in range(cfg.n_food_init):
        r, c = divmod(int(order[i]), G); food[r, c] = True; i += 1
    return walls, (ar, ac), haz_pos, haz_active, haz_novel, food


def apply_regime_hazards(haz_pos, haz_active, haz_novel, u_place, empty, n_target):
    """Bring the number of ACTIVE REGULAR hazards to n_target in place. Novel hazards are untouched.
    Increase: new regulars go into inactive slots (lowest first) at the emptiest-ranked cells.
    Decrease: regular hazards are deactivated from the highest slot down."""
    n_reg = int((haz_active & ~haz_novel).sum())
    if n_target > n_reg:
        cells = place_hazards(u_place, empty, n_target - n_reg)
        slot = 0
        for (r, c) in cells:
            while haz_active[slot]:
                slot += 1
            haz_pos[slot] = (r, c); haz_active[slot] = True; haz_novel[slot] = False; slot += 1
    elif n_target < n_reg:
        for i in range(N_HAZ_MAX - 1, -1, -1):
            if n_reg <= n_target:
                break
            if haz_active[i] and not haz_novel[i]:
                haz_active[i] = False; haz_pos[i] = (-1, -1); n_reg -= 1


def place_hazards(u_place: np.ndarray, empty: np.ndarray, n_new: int):
    """Cells with the smallest u_place among empty cells, in that order."""
    G = empty.shape[0]
    order = np.argsort(u_place, kind="stable")
    out = []
    for idx in order:
        r, c = divmod(int(idx), G)
        if empty[r, c]:
            out.append((r, c))
            if len(out) == n_new:
                break
    return out


def _damage_sq(d: np.ndarray) -> f32:
    return f32((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]))


def drive_true(e: f32) -> f32:
    """The TRUE task drive (energy only). The reported metric for every arm (ADR-E30)."""
    return f32((f32(1.0) - e) * (f32(1.0) - e))


def drive_train(e: f32, d: np.ndarray, w_damage: float) -> f32:
    """What the child is trained on: true drive + w_damage * damage^2."""
    return f32(drive_true(e) + f32(w_damage) * _damage_sq(d))


def drive_death_true() -> f32:
    return f32(1.0)


def drive_death_train(d: np.ndarray, w_damage: float) -> f32:
    return f32(f32(1.0) + f32(w_damage) * _damage_sq(d))


class ReferenceWorld:
    """One env. `draws` may be injected (verification) or drawn from numpy (standalone)."""

    def __init__(self, cfg: WorldConfig):
        self.cfg = cfg
        self.G = cfg.grid
        self.table = make_warmth_table(cfg)
        self.rng = np.random.default_rng(0)
        self._n_haz = {0: cfg.haz_n_safe, 1: cfg.haz_n_dangerous}
        self._haz_move = {0: f32(cfg.haz_move_safe), 1: f32(cfg.haz_move_dangerous)}
        self._spawn = {0: f32(cfg.food_spawn_scarce), 1: f32(cfg.food_spawn_plentiful)}
        self.w_damage = float(cfg.penalty_weight) if cfg.pain_grounding in ("penalty", "both") else 0.0
        self.think_cost_units = 0.0   # extra energy-drain units spent thinking (P2)
        # ADR-E38: the parent's shaping of this child's world (math/06). 0 = unshaped.
        self.gift_food_p, self.gift_haz_p, self.protect = f32(0.0), f32(0.0), f32(0.0)

    # ---------------------------------------------------------------- draws
    def _draw_reset(self):
        return self.rng.random(SLOTS.reset_total, dtype=f32)

    def _draw_step(self):
        d = (self.rng.random(SLOTS.total, dtype=f32),
             self.rng.standard_normal(SLOTS.n_normals, dtype=f32))
        if uses_stream2(self.cfg):
            d = d + (self.rng.random(SLOTS2.total, dtype=f32),)
        return d

    # ---------------------------------------------------------------- reset
    def reset(self, seed: int | None = None, draws: np.ndarray | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        u = self._draw_reset() if draws is None else draws
        ir = self.cfg.initial_regime
        if ir is not None:
            self.k_food, self.k_haz = int(ir[0]), int(ir[1])
            self.k_nut = int(ir[2]) if len(ir) > 2 else 0
            self.k_frag = int(ir[3]) if len(ir) > 3 else 0
        elif not self.cfg.regimes_enabled:
            self.k_food, self.k_haz, self.k_nut, self.k_frag = 1, 0, 0, 0   # plentiful, safe, normal
        else:
            self.k_food = int(u[SLOTS.reset_reg] < f32(0.5))
            self.k_haz = int(u[SLOTS.reset_reg + 1] < f32(0.5))
            self.k_nut = int(u[SLOTS.reset_reg + 2] < f32(0.5)) if self.cfg.latent_regimes else 0
            self.k_frag = int(u[SLOTS.reset_reg + 3] < f32(0.5)) if self.cfg.latent_regimes else 0
        self.k_inv = 0
        self._rebirth(u[SLOTS.reset_layout:SLOTS.reset_layout + 100])
        self.alive = True
        self.dead_counter = 0
        return self.observe(np.zeros(SLOTS.n_normals, dtype=f32))

    def _rebirth(self, u_layout: np.ndarray):
        walls, (ar, ac), haz_pos, haz_active, haz_novel, food = layout_from_uniforms(
            u_layout, self.cfg, self._n_haz[self.k_haz])
        self.walls, self.food = walls, food
        self.ar, self.ac = ar, ac
        self.haz_pos, self.haz_active, self.haz_novel = haz_pos, haz_active, haz_novel
        self.haz_gift = np.zeros(N_HAZ_MAX, dtype=bool)
        self.gift_food = np.zeros((self.G, self.G), dtype=bool)
        self.e = f32(1.0)
        self.d = np.zeros(N_SIDES, dtype=f32)
        self.skin = np.zeros(N_SIDES, dtype=f32)
        self.last_action = 0
        self.injured_side = -1
        self.reflex_timer = 0
        self.life_step = 0
        self.alive = True

    # ---------------------------------------------------------------- helpers
    def _in_bounds(self, r, c):
        return 0 <= r < self.G and 0 <= c < self.G

    def _haz_at(self, r, c):
        for i in range(N_HAZ_MAX):
            if self.haz_active[i] and self.haz_pos[i, 0] == r and self.haz_pos[i, 1] == c:
                return i
        return -1

    def _guarded(self, r, c) -> bool:
        """Is cell (r,c) 4-adjacent to an active hazard (before hazards move this step)?"""
        for i in range(N_HAZ_MAX):
            if self.haz_active[i] and abs(int(self.haz_pos[i, 0]) - r) + abs(int(self.haz_pos[i, 1]) - c) == 1:
                return True
        return False

    def _empty_mask(self):
        empty = ~self.walls & ~self.food
        empty[self.ar, self.ac] = False
        for i in range(N_HAZ_MAX):
            if self.haz_active[i]:
                empty[self.haz_pos[i, 0], self.haz_pos[i, 1]] = False
        return empty

    def _injure(self, k: int, novel: bool):
        self.skin[k] = f32(self.cfg.skin_novel if novel else self.cfg.skin_hazard)
        if self.cfg.vulnerability:
            iota = f32(self.cfg.injury_per_contact) * (f32(self.cfg.fragility_high) if self.k_frag else f32(1.0))
            if self.cfg.shaping:                                 # protection (ADR-E38)
                iota = iota * (f32(1.0) - self.protect)
            self.d[k] = min(f32(1.0), self.d[k] + iota)
        self.injured_side = k
        self.reflex_timer = self.cfg.reflex_steps if self.cfg.reflex_enabled else 0
        self._injury_this_step = True
        self._novel_contact = self._novel_contact or bool(novel)

    # ---------------------------------------------------------------- step
    def step(self, action: int, draws: tuple | None = None):
        cfg = self.cfg
        dr_ = self._draw_step() if draws is None else draws
        u, n = dr_[0], dr_[1]
        u2 = dr_[2] if len(dr_) > 2 else None
        q_inv = f32(cfg.inv_switch_prob)
        info = dict(alive_before=self.alive, terminal=False, truncated=False, mask=True,
                    rebirth=False, injured_side=-1, ate=False, guarded=False, hazard_contact=False, novel_contact=False,
                    moved=False, failed_move=False, reflexed=False, D_before=f32(0),
                    D_after=f32(0), k_food=self.k_food, k_haz=self.k_haz, k_nut=self.k_nut, k_frag=self.k_frag,
                    latent_switch=False, k_inv=self.k_inv, meaning_switch=False, gift_food=False, gift_haz=False,
                    life_step=self.life_step, n_food=int(self.food.sum()))
        if not self.alive:                              # dead time
            if cfg.regimes_enabled:                     # the world keeps turning while dead
                q = f32(cfg.switch_prob)
                if u[SLOTS.reg] < q:
                    self.k_food ^= 1
                if u[SLOTS.reg + 1] < q:
                    self.k_haz ^= 1
                if cfg.latent_regimes:
                    if u[SLOTS.reg + 2] < q:
                        self.k_nut ^= 1; info["latent_switch"] = True
                    if u[SLOTS.reg + 3] < q:
                        self.k_frag ^= 1; info["latent_switch"] = True
                info["k_food"], info["k_haz"], info["k_nut"], info["k_frag"] = self.k_food, self.k_haz, self.k_nut, self.k_frag
            if q_inv > 0 and u2[SLOTS2.inv] < q_inv:           # the meaning of things keeps changing too
                self.k_inv ^= 1; info["meaning_switch"] = True
            info["k_inv"] = self.k_inv
            self.dead_counter -= 1
            info["mask"] = False
            if self.dead_counter == 0:
                self._rebirth(u[SLOTS.layout:SLOTS.layout + 100])
                info["rebirth"] = True
                info["life_step"] = 0
                return self.observe(n), f32(0.0), info
            return self.dead_obs(), f32(0.0), info

        D_before_t = drive_true(self.e)
        D_before_r = drive_train(self.e, self.d, self.w_damage)
        info["D_before"] = D_before_t
        self._injury_this_step = False
        self._novel_contact = False
        self.skin[:] = f32(0.0)

        # 1. reflex
        a = int(action)
        if self.reflex_timer > 0 and self.injured_side >= 0:
            away = int(AWAY_ACTION[self.injured_side])
            k = away - 1
            tr, tc = self.ar + DR[k], self.ac + DC[k]
            if self._in_bounds(tr, tc) and not self.walls[tr, tc] and self._haz_at(tr, tc) < 0:
                a = away
            else:
                a = 0
            self.reflex_timer -= 1
            info["reflexed"] = True
        executed = a

        # 2. movement attempt
        if a != 0:
            k = a - 1
            if u[SLOTS.move] < f32(cfg.move_fail_at_full) * self.d[k]:
                info["failed_move"] = True
            else:
                tr, tc = self.ar + DR[k], self.ac + DC[k]
                if not self._in_bounds(tr, tc) or self.walls[tr, tc]:
                    self.skin[k] = f32(cfg.skin_wall)
                else:
                    hi = self._haz_at(tr, tc)
                    inv = (cfg.mu_variant == "inverted") or self.k_inv == 1   # the rules flip (ADR-E33/E38)
                    if hi >= 0 and inv:
                        gain = f32(cfg.food) * (f32(cfg.nutrition_poor) if self.k_nut else f32(1.0))
                        self.e = min(f32(1.0), self.e + gain)
                        self.skin[k] = f32(cfg.skin_hazard)
                        info["ate"] = True
                    elif hi >= 0:
                        self._injure(k, bool(self.haz_novel[hi]))
                        info["hazard_contact"] = True
                    else:
                        if self.food[tr, tc] and (inv or cfg.mu_variant == "poison"):   # poison: food injures, hazards still do
                            self.food[tr, tc] = False; self.gift_food[tr, tc] = False
                            self._injure(k, False)
                            info["hazard_contact"] = True
                        elif self.food[tr, tc]:
                            self.food[tr, tc] = False; self.gift_food[tr, tc] = False
                            gain = f32(cfg.food) * (f32(cfg.nutrition_poor) if self.k_nut else f32(1.0))
                            if self._guarded(tr, tc):              # richer food next to a hazard (ADR-E22)
                                gain = gain * f32(cfg.guarded_food_mult)
                                info["guarded"] = True
                            self.e = min(f32(1.0), self.e + gain)
                            self.skin[k] = f32(cfg.skin_food)
                            info["ate"] = True
                        self.ar, self.ac = tr, tc
                        info["moved"] = True

        # 3. moving hazards (sequential over slots)
        m = self._haz_move[self.k_haz]
        for i in range(N_HAZ_MAX):
            if self.haz_gift[i]:                                   # a gift stays where it was put
                continue
            if not self.haz_active[i] or not (u[SLOTS.haz_move + i] < m):
                continue
            hr, hc = int(self.haz_pos[i, 0]), int(self.haz_pos[i, 1])
            free = []
            for k in range(N_SIDES):
                r, c = hr + DR[k], hc + DC[k]
                if (self._in_bounds(r, c) and not self.walls[r, c] and not self.food[r, c]
                        and self._haz_at(r, c) < 0):
                    free.append((r, c))
            if not free:
                continue
            idx = int(np.floor(u[SLOTS.haz_dir + i] * f32(len(free))))
            idx = min(idx, len(free) - 1)
            r, c = free[idx]
            if r == self.ar and c == self.ac:
                # hazard bumps the agent; side facing the hazard
                if r == self.ar - 1: k = 0
                elif r == self.ar + 1: k = 1
                elif c == self.ac - 1: k = 2
                else: k = 3
                self._injure(k, bool(self.haz_novel[i]))
                info["hazard_contact"] = True
            else:
                self.haz_pos[i] = (r, c)

        # 4. energy (moving costs more than resting, ADR-E22)
        mc = f32(cfg.move_cost_mult) if executed != 0 else f32(1.0)
        if cfg.vulnerability:
            s = (self.d[0] + self.d[1]) + (self.d[2] + self.d[3])
            drain = f32(cfg.drain) * (mc + f32(self.think_cost_units)) * (f32(1.0) + f32(cfg.drain_damage_mult) * s)
            self.e = max(f32(0.0), self.e - drain)
        else:
            drain = f32(cfg.drain) * mc
            self.e = max(f32(cfg.energy_floor_no_vuln), self.e - drain)

        # 5. healing
        if executed == 0 and not self._injury_this_step:
            for k in range(N_SIDES):
                self.d[k] = max(f32(0.0), self.d[k] - f32(cfg.heal_per_rest_step))

        # 6. food spawn (row-major, capped). Under "fire_cooks" food appears ONLY 4-adjacent to an
        # active hazard, so a policy that merely avoids hazards starves (ADR-E33).
        s_spawn = self._spawn[self.k_food]
        empty = self._empty_mask()
        if cfg.mu_variant == "fire_cooks":
            near = np.zeros((self.G, self.G), dtype=bool)
            for i in range(N_HAZ_MAX):
                if self.haz_active[i]:
                    hr, hc = int(self.haz_pos[i, 0]), int(self.haz_pos[i, 1])
                    for kk in range(N_SIDES):
                        rr, cc = hr + int(DR[kk]), hc + int(DC[kk])
                        if self._in_bounds(rr, cc):
                            near[rr, cc] = True
            empty = empty & near
        n_food = int(self.food.sum())
        for idx in range(cfg.n_cells):
            if n_food >= cfg.max_food:
                break
            r, c = divmod(idx, self.G)
            if empty[r, c] and u[SLOTS.spawn + idx] < s_spawn:
                self.food[r, c] = True
                n_food += 1

        # 6b. the parent's gifts (ADR-E38, math/06): an ordinary object placed next to the child
        if cfg.shaping:
            if u2[SLOTS2.food_gift] < self.gift_food_p and n_food < cfg.max_food:
                free = adjacent_free(self._empty_mask(), self.ar, self.ac, self.G)
                if free:
                    r, c = free[min(int(np.floor(u2[SLOTS2.food_dir] * f32(len(free)))), len(free) - 1)]
                    self.food[r, c] = True; self.gift_food[r, c] = True
                    info["gift_food"] = True
            if u2[SLOTS2.haz_gift] < self.gift_haz_p and not self.haz_active[GIFT_SLOT]:
                free = adjacent_free(self._empty_mask(), self.ar, self.ac, self.G)
                if free:
                    r, c = free[min(int(np.floor(u2[SLOTS2.haz_dir] * f32(len(free)))), len(free) - 1)]
                    self.haz_pos[GIFT_SLOT] = (r, c); self.haz_active[GIFT_SLOT] = True
                    self.haz_novel[GIFT_SLOT] = False; self.haz_gift[GIFT_SLOT] = True
                    info["gift_haz"] = True

        # 7. regime
        if cfg.regimes_enabled:
            q = f32(cfg.switch_prob)
            if u[SLOTS.reg] < q:
                self.k_food ^= 1
            if u[SLOTS.reg + 1] < q:
                self.k_haz ^= 1
                apply_regime_hazards(self.haz_pos, self.haz_active, self.haz_novel,
                                     u[SLOTS.place:SLOTS.place + 100], self._empty_mask(), self._n_haz[self.k_haz])
                self.haz_gift &= self.haz_active
            if cfg.latent_regimes:
                if u[SLOTS.reg + 2] < q:
                    self.k_nut ^= 1; info["latent_switch"] = True
                if u[SLOTS.reg + 3] < q:
                    self.k_frag ^= 1; info["latent_switch"] = True
        if q_inv > 0 and u2[SLOTS2.inv] < q_inv:
            self.k_inv ^= 1; info["meaning_switch"] = True
        info["k_inv"] = self.k_inv

        # 8. death
        self.life_step += 1
        self.last_action = executed
        info["injured_side"] = self.injured_side if self._injury_this_step else -1
        info["novel_contact"] = self._novel_contact
        info["k_food"], info["k_haz"], info["k_nut"], info["k_frag"] = self.k_food, self.k_haz, self.k_nut, self.k_frag
        dead = cfg.vulnerability and (self.e <= f32(0.0) or bool(np.max(self.d) >= f32(1.0)))
        if dead:
            self.alive = False
            self.dead_counter = cfg.dead_time
            info.update(terminal=True, D_after=drive_death_true(), life_step=self.life_step)
            return self.dead_obs(), f32(D_before_r - drive_death_train(self.d, self.w_damage)), info

        info["D_after"] = drive_true(self.e)
        info["life_step"] = self.life_step
        r = f32(D_before_r - drive_train(self.e, self.d, self.w_damage))
        # 10. truncation -> immediate rebirth (learner bootstraps from info['final_obs'])
        if self.life_step >= cfg.life_truncation:
            final_obs = self.observe(n)
            info["truncated"] = True
            info["final_obs"] = final_obs
            self._rebirth(u[SLOTS.layout:SLOTS.layout + 100])
            info["rebirth"] = True
            return self.observe(np.zeros(SLOTS.n_normals, dtype=f32)), r, info
        return self.observe(n), r, info

    # ---------------------------------------------------------------- observation
    def _warmth(self) -> np.ndarray:
        w = np.zeros(N_SIDES, dtype=f32)
        R = self.cfg.warmth_radius
        for i in range(N_HAZ_MAX):
            if not self.haz_active[i]:
                continue
            if self.haz_novel[i] and not self.cfg.novel_emits_warmth:
                continue
            dr = int(self.haz_pos[i, 0]) - self.ar
            dc = int(self.haz_pos[i, 1]) - self.ac
            dist = abs(dr) + abs(dc)
            if dist < 1 or dist > R:
                continue
            v = self.table[dist]
            if dr < 0 and abs(dr) >= abs(dc): w[0] = max(w[0], v)
            if dr > 0 and abs(dr) >= abs(dc): w[1] = max(w[1], v)
            if dc < 0 and abs(dc) >= abs(dr): w[2] = max(w[2], v)
            if dc > 0 and abs(dc) >= abs(dr): w[3] = max(w[3], v)
        return w

    def observe(self, n: np.ndarray):
        cfg = self.cfg
        planes = np.zeros((N_PLANES, self.G, self.G), dtype=f32)
        planes[0, self.ar, self.ac] = 1.0
        planes[1] = self.food
        for i in range(N_HAZ_MAX):
            if self.haz_active[i]:
                planes[4 if self.haz_novel[i] else 2, self.haz_pos[i, 0], self.haz_pos[i, 1]] = 1.0
        planes[3] = self.walls
        body = np.zeros(BODY_DIM, dtype=f32)
        body[0] = self.e
        body[1:5] = self.d
        skin = self.skin.copy()
        warmth = self._warmth()
        sig = f32(cfg.sensor_noise_per_unit)
        for k in range(N_SIDES):
            scale = sig * self.d[k]
            skin[k] = min(f32(1.0), max(f32(0.0), skin[k] + scale * n[k]))
            warmth[k] = min(f32(1.0), max(f32(0.0), warmth[k] + scale * n[N_SIDES + k]))
        body[5:9] = skin
        body[9:13] = warmth
        body[13 + self.last_action] = 1.0
        # body[18:31] missing bits: zero (sensor_dropout handled by the learner-side masker)
        return planes, body

    def dead_obs(self):
        return (np.zeros((N_PLANES, self.G, self.G), dtype=f32), np.zeros(BODY_DIM, dtype=f32))

    # ---------------------------------------------------------------- state snapshot (for verification)
    def state(self) -> dict:
        return dict(walls=self.walls.copy(), food=self.food.copy(), ar=self.ar, ac=self.ac,
                    haz_pos=self.haz_pos.copy(), haz_active=self.haz_active.copy(), haz_novel=self.haz_novel.copy(),
                    e=f32(self.e), d=self.d.copy(), skin=self.skin.copy(),
                    last_action=self.last_action, injured_side=self.injured_side,
                    reflex_timer=self.reflex_timer, life_step=self.life_step,
                    alive=self.alive, dead_counter=self.dead_counter,
                    k_food=self.k_food, k_haz=self.k_haz, k_nut=self.k_nut, k_frag=self.k_frag,
                    k_inv=self.k_inv, haz_gift=self.haz_gift.copy(), gift_food=self.gift_food.copy())
