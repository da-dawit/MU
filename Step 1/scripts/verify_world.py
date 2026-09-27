"""World verification gate (ADR-E16).

1. Bit-exact: batched world vs reference world on the same random draws.
2. Property tests: energy accounting, death/dead-time, reflex, injury effects, dwell.
3. Calibration: random policy and scripted forager, per regime -> results/calibration.json

Run:  PYTHONPATH="Step 1" python "Step 1/scripts/verify_world.py" [--steps 4000] [--envs 16]
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from step1.config import WorldConfig, default_config_path, N_SIDES, N_HAZ_MAX   # noqa: E402
from step1.world.reference import ReferenceWorld, SLOTS, drive_true, drive_train   # noqa: E402
from step1.world.batched import BatchedWorld                                      # noqa: E402
from step1.world.policies import forager_policy, random_policy                    # noqa: E402

f32 = np.float32


# ----------------------------------------------------------------------------- 1. bit-exact
def _cmp_state(sb: dict, sr: dict) -> list[str]:
    bad = []
    for k in sr:
        a, b = sb[k], sr[k]
        if isinstance(b, np.ndarray):
            if a.shape != b.shape or not np.array_equal(a, b):
                bad.append(k)
        else:
            if a != b:
                bad.append(k)
    return bad


def bit_exact(cfg: WorldConfig, B: int, steps: int, seed: int, device: str = "cpu", reshape_every: int = 0) -> dict:
    """reshape_every > 0 (needs cfg.shaping): every that many steps draw fresh per-env shaping
    (gift probabilities, protection) and give each reference env the same float32 values."""
    bw = BatchedWorld(cfg, B, seed=seed, device=device)
    (pl_b, bo_b) = bw.reset(); pl_b, bo_b = pl_b.cpu(), bo_b.cpu()
    refs = [ReferenceWorld(cfg) for _ in range(B)]
    ru = bw.last_draws["reset_u"].cpu().numpy()
    for b in range(B):
        pl_r, bo_r = refs[b].reset(draws=ru[b])
        assert np.array_equal(pl_b[b].numpy(), pl_r) and np.array_equal(bo_b[b].numpy(), bo_r), "reset obs mismatch"
        assert not _cmp_state(bw.state(b), refs[b].state()), "reset state mismatch"
    rng = np.random.default_rng(seed + 1)
    n_trans = 0; mismatches = 0; first = None
    counts = dict(deaths=0, rebirths=0, contacts=0, ate=0, reflex=0, flips=0, trunc=0)
    t0 = time.time()
    for t in range(steps):
        if reshape_every and t % reshape_every == 0:
            fp = rng.uniform(0, 0.3, B).astype(np.float32); hp = rng.uniform(0, 0.3, B).astype(np.float32)
            pr_ = rng.uniform(0, 0.9, B).astype(np.float32)
            bw.set_shaping(torch.from_numpy(fp), torch.from_numpy(hp), torch.from_numpy(pr_))
            for b in range(B):
                refs[b].gift_food_p, refs[b].gift_haz_p, refs[b].protect = fp[b], hp[b], pr_[b]
        acts = rng.integers(0, 5, size=B)
        (pl_b, bo_b), r_b, info_b = bw.step(torch.from_numpy(acts))
        pl_b, bo_b, r_b = pl_b.cpu(), bo_b.cpu(), r_b.cpu()
        info_b = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in info_b.items()}
        u = bw.last_draws["u"].cpu().numpy(); n = bw.last_draws["n"].cpu().numpy()
        u2 = bw.last_draws["u2"].cpu().numpy() if "u2" in bw.last_draws else None
        for b in range(B):
            dr_ = (u[b], n[b]) if u2 is None else (u[b], n[b], u2[b])
            (pl_r, bo_r), r_r, info_r = refs[b].step(int(acts[b]), draws=dr_)
            n_trans += 1
            bad = _cmp_state(bw.state(b), refs[b].state())
            if not np.array_equal(pl_b[b].numpy(), pl_r): bad.append("planes")
            if not np.array_equal(bo_b[b].numpy(), bo_r): bad.append("body")
            if np.float32(r_b[b].item()) != np.float32(r_r): bad.append("reward")
            for key in ("terminal", "truncated", "mask", "rebirth", "ate", "guarded", "hazard_contact", "novel_contact", "latent_switch",
                        "moved", "failed_move", "reflexed", "injured_side", "k_food", "k_haz", "k_nut", "k_frag",
                        "k_inv", "meaning_switch", "gift_food", "gift_haz"):
                vb = info_b[key][b].item(); vr = info_r[key]
                if bool(vb) != bool(vr) if isinstance(vr, (bool, np.bool_)) else int(vb) != int(vr):
                    bad.append("info." + key)
            if bad:
                mismatches += 1
                if first is None:
                    first = dict(step=t, env=b, fields=bad)
            counts["deaths"] += int(info_r["terminal"]); counts["rebirths"] += int(info_r["rebirth"])
            counts["contacts"] += int(info_r["hazard_contact"]); counts["ate"] += int(info_r["ate"])
            counts["reflex"] += int(info_r["reflexed"]); counts["trunc"] += int(info_r["truncated"])
            counts["flips"] += int(info_r["meaning_switch"])
            counts["gifts"] = counts.get("gifts", 0) + int(info_r["gift_food"]) + int(info_r["gift_haz"])
        if mismatches and first is not None and t - first["step"] > 2:
            break
    return dict(transitions=n_trans, mismatches=mismatches, first_mismatch=first,
                events=counts, seconds=round(time.time() - t0, 1),
                batched_steps_per_s=round(steps * B / max(1e-9, time.time() - t0)))


# ----------------------------------------------------------------------------- 1e. shaping (ADR-E38)
def shaping_properties(cfg: WorldConfig, seed: int, B: int = 64, steps: int = 1500) -> dict:
    """V0 zero shaping == unshaped world on the main stream; gifts land adjacent; clear_gifts removes
    exactly the gifts; protection scales injury by (1 - pi); meaning flips invert food/hazard."""
    out = {}
    # V0: shaping switched on with all knobs at 0 is the unshaped world, state for state
    a = BatchedWorld(WorldConfig(**{**cfg.__dict__, "shaping": True}), B, seed=seed)
    b = BatchedWorld(WorldConfig(**{**cfg.__dict__, "shaping": False}), B, seed=seed)
    a.reset(); b.reset(); g = torch.Generator().manual_seed(seed); same = True
    for _ in range(steps):
        act = torch.randint(0, 5, (B,), generator=g)
        a.step(act); b.step(act)
        same &= all(not _cmp_state({k: v for k, v in a.state(i).items() if k not in ("k_inv", "haz_gift", "gift_food")},
                                   {k: v for k, v in b.state(i).items() if k not in ("k_inv", "haz_gift", "gift_food")})
                    for i in range(0, B, 7))
    out["V0_zero_shaping_is_unshaped"] = bool(same)
    # gifts adjacent + clear_gifts exact
    w = BatchedWorld(WorldConfig(**{**cfg.__dict__, "shaping": True}), B, seed=seed + 1); w.reset()
    w.set_shaping(0.5, 0.5, 0.0); adj_ok = True; n_gifts = 0
    for _ in range(300):
        _, _, info = w.step(torch.zeros(B, dtype=torch.long))          # stand still: gifts appear around you
        for i in torch.nonzero(info["gift_haz"]).squeeze(1).tolist():
            r, c = w.haz_pos[i, N_HAZ_MAX - 1].tolist(); n_gifts += 1
            adj_ok &= abs(r - int(w.ar[i])) + abs(c - int(w.ac[i])) == 1
        n_gifts += int(info["gift_food"].sum())
    food_before = w.food.clone(); gifts = w.gift_food.clone(); nat_haz = w.haz_active & ~w.haz_gift
    w.clear_gifts()
    out["gifts_placed"] = n_gifts
    out["gift_hazard_adjacent"] = bool(adj_ok) and n_gifts > 0
    out["clear_removes_exactly_gifts"] = bool(torch.equal(w.food, food_before & ~gifts)) and bool(torch.equal(w.haz_active, nat_haz))
    # protection: one hazard contact at pi = 0.9 costs 10% of the unprotected injury
    from step1.world.reference import ReferenceWorld as RW
    dmg = {}
    for pi in (0.0, 0.9):
        rw = RW(WorldConfig(**{**cfg.__dict__, "shaping": True, "regimes_enabled": False, "latent_regimes": False}))
        rw.reset(seed=3); rw.protect = np.float32(pi); rw._novel_contact = False
        rw._injure(0, False); dmg[pi] = float(rw.d[0])
    out["protection_scales_injury"] = abs(dmg[0.9] - 0.1 * dmg[0.0]) < 1e-6
    # meaning flip: with k_inv = 1, stepping onto food injures and onto a hazard feeds
    rw = RW(WorldConfig(**{**cfg.__dict__, "regimes_enabled": False, "latent_regimes": False, "inv_switch_prob": 1e-9}))
    rw.reset(seed=4); rw.k_inv = 1; rw.e = np.float32(0.5)
    rw.food[:] = False; rw.walls[:] = False; rw.haz_active[:] = False
    rw.ar, rw.ac = 5, 5; rw.food[4, 5] = True; rw.haz_active[0] = True; rw.haz_pos[0] = (6, 5)
    z = np.zeros(SLOTS.total, dtype=np.float32) + 0.99; nn_ = np.zeros(SLOTS.n_normals, dtype=np.float32)
    u2 = np.ones(5, dtype=np.float32)
    _, _, i1 = rw.step(1, draws=(z, nn_, u2))                           # up onto food
    rw.reflex_timer = 0
    rw.ar, rw.ac = 5, 5; rw.haz_pos[0] = (6, 5); e0 = float(rw.e)
    _, _, i2 = rw.step(2, draws=(z, nn_, u2))                           # down onto the hazard
    out["inverted_food_injures"] = bool(i1["hazard_contact"]) and not bool(i1["ate"])
    out["inverted_hazard_feeds"] = bool(i2["ate"]) and float(rw.e) > e0 - 0.05
    return out


# ----------------------------------------------------------------------------- 2. properties
def properties(cfg: WorldConfig, seed: int) -> dict:
    out = {}
    w = ReferenceWorld(cfg); w.reset(seed=seed)
    rng = np.random.default_rng(seed)
    # (a) energy accounting + (b) death/dead time + (c) reflex + (d) injury increments
    ok_energy = ok_dead = ok_reflex = ok_injury = ok_heal = True
    dead_len = []; in_dead = 0; pending_reflex = None
    for t in range(20000):
        a = int(rng.integers(0, 5))
        e0, d0 = f32(w.e), w.d.copy(); alive0 = w.alive
        (pl, bo), r, info = w.step(a)
        if alive0 and not info["terminal"] and not info["truncated"] and not info["latent_switch"]:
            ate = info["ate"]
            gain = f32(cfg.food) * (f32(cfg.nutrition_poor) if w.k_nut else f32(1.0))
            if info["guarded"]:
                gain = gain * f32(cfg.guarded_food_mult)
            e_expect = min(f32(1.0), e0 + gain) if ate else e0
            s = (w.d[0] + w.d[1]) + (w.d[2] + w.d[3])
            mc = f32(cfg.move_cost_mult) if w.last_action != 0 else f32(1.0)
            e_expect = max(f32(0.0), e_expect - f32(cfg.drain) * mc * (f32(1.0) + f32(cfg.drain_damage_mult) * s))
            # drain uses pre-healing damage; on rest steps w.d has already healed, so check only non-rest steps
            if w.last_action != 0 and f32(w.e) != e_expect:
                ok_energy = False
            if info["hazard_contact"]:
                k = info["injured_side"]
                iota = f32(cfg.injury_per_contact) * (f32(cfg.fragility_high) if w.k_frag else f32(1.0))
                lo = min(f32(1.0), d0[k] + iota)                                  # one contact on side k
                hi = min(f32(1.0), lo + iota)                                     # bumped twice on the same side (sequential float32 adds)
                if not (lo <= w.d[k] <= hi):
                    ok_injury = False
                pending_reflex = (k, w.ar, w.ac)
            elif pending_reflex is not None:
                k, ar, ac = pending_reflex
                if info["reflexed"]:
                    # Assert only the unambiguous property: IF the reflex moved the agent, it moved
                    # AWAY from the injured side. Whether it *could* move is decided pre-step, before
                    # hazards move, so judging "the target was free" from post-step state is invalid
                    # (it produced 3 spurious failures in 71 under mu_variant=fire_cooks).
                    if info["moved"]:
                        dr, dc = w.ar - ar, w.ac - ac
                        exp = {0: (1, 0), 1: (-1, 0), 2: (0, 1), 3: (0, -1)}[k]
                        if (dr, dc) != exp:
                            ok_reflex = False
                else:
                    ok_reflex = False
                pending_reflex = None
            if a == 0 and not info["hazard_contact"] and not info["reflexed"]:
                for k in range(N_SIDES):
                    if w.d[k] != max(f32(0.0), d0[k] - f32(cfg.heal_per_rest_step)):
                        ok_heal = False
        if info["terminal"] or info["truncated"] or info["rebirth"] or info["latent_switch"]:
            # a latent switch makes the step skip the checks below, so a pending reflex must be
            # dropped too or it is judged one step late
            pending_reflex = None
        if info["terminal"]:
            in_dead = 1
        elif in_dead and info["rebirth"]:
            dead_len.append(in_dead); in_dead = 0
            if not (w.e == 1.0 and w.d.max() == 0.0 and w.life_step == 0):
                ok_dead = False
        elif in_dead:
            in_dead += 1
    out["energy_accounting"] = ok_energy
    out["injury_increment"] = ok_injury
    out["reflex_moves_away"] = ok_reflex
    out["healing_at_rest"] = ok_heal
    out["dead_time_exact"] = ok_dead and (len(dead_len) == 0 or all(x == cfg.dead_time for x in dead_len))
    out["n_deaths_observed"] = len(dead_len)
    # (e) movement failure rate at fixed damage
    w2 = ReferenceWorld(WorldConfig(**{**cfg.__dict__, "reflex_enabled": False, "regimes_enabled": False, "initial_regime": (1, 0, 0, 0)}))
    w2.reset(seed=seed + 7)
    fails = tries = 0
    for t in range(4000):
        w2.d[:] = f32(0.5); w2.e = f32(1.0)
        (_, _), _, info = w2.step(int(rng.integers(1, 5)))
        if info["rebirth"] or not info["alive_before"]:
            continue
        tries += 1; fails += int(info["failed_move"])
    rate = fails / max(1, tries)
    out["move_fail_rate_at_d0.5"] = round(rate, 3)
    out["move_fail_rate_ok"] = abs(rate - cfg.move_fail_at_full * 0.5) < 0.03
    # (f) regime dwell
    w3 = ReferenceWorld(cfg); w3.reset(seed=seed + 11)
    runs = []; cur = 0; last = w3.k_food
    for t in range(200000):
        w3.step(0)
        if w3.k_food != last:
            runs.append(cur); cur = 0; last = w3.k_food
        cur += 1
        if w3.e <= 0 and w3.alive:
            pass
    mean_dwell = float(np.mean(runs)) if runs else float("nan")
    out["mean_food_dwell"] = round(mean_dwell, 1)
    out["dwell_ok"] = abs(mean_dwell - 1.0 / cfg.switch_prob) < 0.15 / cfg.switch_prob
    # (g) no-vulnerability control: no injury, no death
    cfgn = WorldConfig(**{**cfg.__dict__, "vulnerability": False})
    w4 = ReferenceWorld(cfgn); w4.reset(seed=seed + 3)
    ok = True
    for t in range(5000):
        (_, _), _, info = w4.step(int(rng.integers(0, 5)))
        if info["terminal"] or w4.d.max() > 0 or w4.e < cfgn.energy_floor_no_vuln - 1e-6:
            ok = False; break
    out["no_vulnerability_control_ok"] = ok
    return out


# ----------------------------------------------------------------------------- 3. calibration
def calibrate(cfg: WorldConfig, seed: int, lives: int = 60) -> dict:
    res = {}
    for name, pol in (("random", "random"), ("forager", "forager")):
        for kf, kh in ((0, 0), (0, 1), (1, 0), (1, 1)):
            c = WorldConfig(**{**cfg.__dict__, "initial_regime": (kf, kh, 0, 0), "regimes_enabled": False})
            c.k_fixed = True
            w = ReferenceWorld(c); w.reset(seed=seed)
            rng = np.random.default_rng(seed)
            life_len = []; ate = 0; steps_alive = 0; moves_ok = 0; contacts = 0; deaths_by = {"energy": 0, "damage": 0}
            n_lives = 0; steps = 0
            while n_lives < lives and steps < 200000:
                a = random_policy(rng) if pol == "random" else forager_policy(w, rng)
                (_, _), r, info = w.step(a)
                steps += 1
                if info["alive_before"]:
                    steps_alive += 1; ate += int(info["ate"]); moves_ok += int(info["moved"]); contacts += int(info["hazard_contact"])
                if info["terminal"]:
                    n_lives += 1; life_len.append(info["life_step"])
                    deaths_by["energy" if w.e <= 0 else "damage"] += 1
                if info["truncated"]:
                    n_lives += 1; life_len.append(info["life_step"])
            key = f"{name}/food={'plentiful' if kf else 'scarce'}/haz={'dangerous' if kh else 'safe'}"
            lam = ate / max(1, moves_ok)
            res[key] = dict(mean_life=round(float(np.mean(life_len)) if life_len else 0.0, 1),
                            median_life=round(float(np.median(life_len)) if life_len else 0.0, 1),
                            lambda_food_per_move=round(lam, 4),
                            lambda_f_over_delta=round(lam * cfg.food / cfg.drain, 3),
                            contacts_per_1000=round(1000 * contacts / max(1, steps_alive), 2),
                            deaths=deaths_by, lives=n_lives)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(default_config_path()))
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-calib", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    cfg = WorldConfig.from_yaml(args.config)
    torch.set_num_threads(4)

    print("== 1. bit-exact (batched vs reference, same draws) ==")
    be = bit_exact(cfg, args.envs, args.steps, args.seed, device=args.device)
    print(json.dumps(be, indent=1))
    print("== 1a. bit-exact with a novel hazard (n_novel=1) ==")
    cfg_nov = WorldConfig(**{**cfg.__dict__, "n_novel": 1})
    be2 = bit_exact(cfg_nov, 8, 1500, args.seed + 5, device=args.device)
    print(json.dumps({k: be2[k] for k in ("transitions", "mismatches", "first_mismatch")}))
    print("== 1d. bit-exact with per-env meaning flips + parent shaping on (ADR-E38, rates raised to exercise every path) ==")
    cfg_sh = WorldConfig(**{**cfg.__dict__, "inv_switch_prob": 0.02, "shaping": True})
    be3 = bit_exact(cfg_sh, 16, 3000, args.seed + 11, device=args.device, reshape_every=40)
    print(json.dumps({k: be3[k] for k in ("transitions", "mismatches", "first_mismatch", "events")}))
    print("== 1f. bit-exact under the poison variant (food injures, hazards still injure) ==")
    be4 = bit_exact(WorldConfig(**{**cfg.__dict__, "mu_variant": "poison"}), 16, 2000, args.seed + 13, device=args.device)
    print(json.dumps({k: be4[k] for k in ("transitions", "mismatches", "first_mismatch", "events")}))
    print("== 1e. shaping properties (math/06) ==")
    sp = shaping_properties(cfg, args.seed)
    print(json.dumps(sp))
    print("== 1c. novel hazard properties + transform sanity ==")
    wn = ReferenceWorld(cfg_nov); wn.reset(seed=args.seed + 9); rng9 = np.random.default_rng(9)
    novel_seen = skin_ok = True; n_nov_contacts = 0
    for t in range(6000):
        (pl, bo), _, info = wn.step(int(rng9.integers(0, 5)))
        if info["alive_before"] and not info["terminal"]:
            if pl[4].sum() < 1 and wn.alive: novel_seen = False
            if info["hazard_contact"] and wn.haz_novel[wn._haz_at(wn.ar + [-1, 1, 0, 0][info["injured_side"]], wn.ac + [0, 0, -1, 1][info["injured_side"]])] if wn._haz_at(wn.ar + [-1, 1, 0, 0][info["injured_side"]], wn.ac + [0, 0, -1, 1][info["injured_side"]]) >= 0 else False:
                n_nov_contacts += 1
                if abs(float(wn.skin[info["injured_side"]]) - cfg.skin_novel) > 0.25: skin_ok = False
    from step1.world.transforms import TransformedWorld
    tw = TransformedWorld(BatchedWorld(cfg, 4, seed=1), "mirror")
    (p0, b0) = tw.reset(1); (p1, b1) = tw.world.observe(torch.zeros(4, SLOTS.n_normals))
    mirror_ok = bool(torch.equal(torch.flip(p0, dims=[-1]), p1)) and bool(torch.equal(b0[:, 0], b1[:, 0]))
    ta = TransformedWorld(BatchedWorld(cfg, 4, seed=1), "action_perm", seed=3)
    aperm_ok = bool(torch.equal(ta.inv[ta.perm], torch.arange(5)))
    props_extra = dict(novel_plane_present=novel_seen, novel_skin_intensity_ok=skin_ok, novel_contacts=n_nov_contacts,
                       mirror_roundtrip_ok=mirror_ok, action_perm_inverse_ok=aperm_ok)
    print(json.dumps(props_extra))
    print("== 1b. batched throughput alone (B=256, random actions) ==")
    bw = BatchedWorld(cfg, 256, seed=args.seed, device=args.device); bw.reset()
    g = torch.Generator().manual_seed(1)
    t0 = time.time(); n_steps = 300
    for _ in range(n_steps):
        bw.step(torch.randint(0, 5, (256,), generator=g))
    if args.device != "cpu" and torch.cuda.is_available(): torch.cuda.synchronize()
    thr = dict(env_steps_per_s=round(256 * n_steps / (time.time() - t0)), ms_per_batched_step=round(1000 * (time.time() - t0) / n_steps, 2))
    print(json.dumps(thr))
    print("== 2. properties ==")
    pr = properties(cfg, args.seed)
    print(json.dumps(pr, indent=1))
    out = dict(bit_exact=be, bit_exact_novel=be2, bit_exact_shaping=be3, shaping_properties=sp,
               throughput=thr, properties=pr, extra=props_extra)
    if not args.skip_calib:
        print("== 3. calibration ==")
        cal = calibrate(cfg, args.seed)
        for k, v in cal.items():
            print(f"{k:45s} life={v['mean_life']:7.1f}  lam*f/delta={v['lambda_f_over_delta']:6.3f}  contacts/1k={v['contacts_per_1000']:5.1f}  deaths={v['deaths']}")
        out["calibration"] = cal
    Path("results").mkdir(exist_ok=True)
    json.dump(out, open("results/world_verification.json", "w"), indent=1, default=str)
    passed = (be["mismatches"] == 0 and be2["mismatches"] == 0 and be3["mismatches"] == 0 and be4["mismatches"] == 0
              and be3["events"]["flips"] > 0 and be3["events"].get("gifts", 0) > 0
              and all(v for k, v in sp.items() if isinstance(v, bool))
              and all(v for k, v in pr.items() if isinstance(v, bool))
              and all(v for k, v in props_extra.items() if isinstance(v, bool)))
    print("\nGATE:", "PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
