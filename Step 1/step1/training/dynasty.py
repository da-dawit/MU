"""The generational loop for Step 1 (IDEA §5–§6). Parent classes are ported from igen_ppo;
the loop keeps its semantics: elitist warm start, explore-then-consolidate, parent elitism,
level-based window reward with a record bonus (math/02 Prop 3). The sender update into the
child's bottleneck is applied per window with a one-step bootstrapped advantage (math/03).
Methods: emergent | telemetry | random_parent | vanilla."""
from __future__ import annotations

import json, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ..config import WorldConfig, N_ACTIONS
from ..world.batched import BatchedWorld
from ..agent.child import ChildEmergent
from ..agent.parent import (ParentLearned, ParentValueBaseline, ParentRandom, VANILLA_KNOBS, ShaperRandom,
                            SHAPE_NEUTRAL, reinforce_parent_generation, set_ent_ceil, inverse_ranges)
from ..agent.telemetry import AffectiveTracker, AFFECT_DIM
from .wandb_logger import WandbLogger

METHODS = ("emergent", "telemetry", "random_parent", "vanilla")


def run_dynasty(cfg_path: str, method: str, seed: int, overrides: dict | None = None,
                log=print, out_dir: str | None = None, trace_rollouts: int = 0, device: str = "cpu",
                wandb_group: str | None = None, wandb_name: str | None = None, wandb_tags=None) -> dict:
    assert method in METHODS, method
    ov = overrides or {}
    raw = yaml.safe_load(open(cfg_path))
    wb_cfg = dict(raw.get("wandb", {})); wb_cfg.update(ov.get("wandb", {}))
    wb = WandbLogger(project=wb_cfg.get("project", "igen-emergent-step1"), entity=wb_cfg.get("entity"),
                     enabled=bool(wb_cfg.get("enabled", False)), mode=wb_cfg.get("mode", "online"))
    wcfg = WorldConfig.from_yaml(cfg_path, ov.get("world", {}))
    acfg, pcfg, dcfg = raw["child"], raw["parent"], dict(raw["dynasty"], **ov.get("dynasty", {}))
    def _merge(base, over):
        out = dict(base)
        for k, v in (over or {}).items():
            out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
        return out
    acfg = _merge(acfg, ov.get("child", {})); pcfg = _merge(pcfg, ov.get("parent", {}))
    world_device = ov.get("world_device", raw.get("world", {}).get("device", "cpu"))
    if world_device == "auto":
        world_device = device
    B = int(ov.get("num_envs", raw["world"]["num_envs"]))
    T = int(ov.get("rollout_len", raw["world"]["rollout_len"]))
    G = int(ov.get("generations", dcfg["generations"]))
    U = int(ov.get("updates_per_gen", dcfg["updates_per_gen"]))
    W = int(pcfg["update_every"])
    comm_coef = float(acfg["comm"]["coef"]); gamma_p = 0.8
    torch.manual_seed(seed); rng = np.random.default_rng(seed)

    world = BatchedWorld(wcfg, B, seed=seed, device=world_device)
    eval_world = BatchedWorld(wcfg, B, seed=seed + 100_000, device=world_device)
    wb.start(name=wandb_name or f"{method}_seed{seed}", group=wandb_group or method, job_type=method,
             config=dict(method=method, seed=seed, B=B, T=T, G=G, U=U, W=W, device=device, world=wcfg.__dict__,
                         child=acfg, parent=pcfg, dynasty=dcfg, overrides=ov), tags=wandb_tags)
    global_update = 0
    learned = method in ("emergent", "telemetry")
    in_dim = acfg["mode"]["z_dim"] if method == "emergent" else AFFECT_DIM
    if "ent_ceil" in pcfg:
        set_ent_ceil(pcfg["ent_ceil"])                       # ADR-E28: must precede ParentLearned()
    # ADR-E38 (math/06): the parent's lever is the child's WORLD. mode: learned | random | fixed | oracle | none.
    # Curriculum knobs then follow the searched schedule for every arm; only the shaping source differs.
    shp = pcfg.get("shaping")
    sh_mode = shp["mode"] if shp else None
    if sh_mode:
        assert wcfg.shaping, "shaping arms need world.shaping: true"
        assert pcfg.get("schedule") is not None, "shaping arms hold the curriculum on the searched schedule"
        assert (sh_mode == "learned") == learned, f"shaping mode {sh_mode} with method {method}"
        sh_lesson = int(shp.get("lesson", 3))
        # gate V4 (OBS 5.22): the FIRST unshaped rollout still carries the lesson's body state (+0.025 on a
        # trained child); from the second on it is noise. The reward skips `washout` test updates.
        sh_washout = int(shp.get("washout", 1))
        assert 0 < sh_lesson and sh_lesson + sh_washout < int(pcfg["update_every"]), "no scored test update left"
        sh_fixed = tuple(shp.get("fixed", SHAPE_NEUTRAL))
        sh_oracle_k = tuple(shp.get("oracle_k", (0.1, 0.1, 0.5))); sh_oracle_H = int(shp.get("oracle_H", 1000))
        shaper_rand = ShaperRandom(np.random.default_rng(seed + 31)) if sh_mode == "random" else None
    parent = (ParentLearned(in_dim, lever="shaping", init_shape=tuple(shp.get("init", (0.03, 0.03, 0.2))))
              if sh_mode == "learned" else ParentLearned(in_dim, n_active=int(pcfg.get("n_active", 3)))) if learned else None
    if parent is not None and pcfg.get("init_knobs"):         # start the parent at a known-good curriculum
        with torch.no_grad():
            parent.head.bias.copy_(torch.tensor(inverse_ranges(*pcfg["init_knobs"])))
    baseline = ParentValueBaseline(in_dim) if learned else None
    parent_opt = torch.optim.Adam(parent.parameters(), lr=float(pcfg["lr"])) if learned else None
    baseline_opt = torch.optim.Adam(baseline.parameters(), lr=float(pcfg["lr"])) if learned else None
    randp = ParentRandom(rng) if method == "random_parent" else None
    fixed_knobs = pcfg.get("fixed_knobs")            # e.g. [0.06, 1.0, 0.99]
    anneal = pcfg.get("anneal_ent")                  # e.g. [0.10, 0.02] over gen_frac
    # ADR-E27: a linear schedule for every knob, start -> end over gen_frac. 6 numbers, searchable.
    sched = pcfg.get("schedule")                     # dict(ent=[a,b], lr=[a,b], gamma=[a,b], eta=[a,b] optional)
    # ADR-E29: the only lever whose right value cannot be a function of the clock, because regime
    # switches happen at random times. "learn_eta_only" runs the searched blind schedule for the three
    # curriculum knobs and lets the LEARNED parent set eta_obj from the child's state.
    learn_eta_only = bool(pcfg.get("learn_eta_only", False))   # if set, use parent.n_active: 4
    # ADR-E31: one curriculum per environment. The parent reads each child's own z instead of the
    # batch mean, and its REINFORCE gets B samples per window instead of 1.
    per_env = bool(pcfg.get("per_env", False)) or sh_mode == "learned"
    eta_default = float(pcfg.get("eta_obj", 0.30))
    # ADR-E30: the candidate lever. Deliberately NOT a parent knob yet — the headroom pre-test
    # (scripts/lever_headroom.py) must pass Q1 and Q2 before any controller is built for it.
    w_damage_cfg = pcfg.get("w_damage")
    # ADR-E34 internalization: from this generation on the parent is SILENT and the child runs on
    # default knobs. If it has internalised the regulation, performance should hold; if the parent was
    # doing the work from outside, it should drop. Also logs what the parent WOULD have said, so a
    # probe can ask whether z predicts it.
    withdraw_after = pcfg.get("withdraw_after_gen")
    withdrawn = (withdraw_after is not None and g >= int(withdraw_after)) if False else False
    # ADR-E25: the parent's credit horizon and how many decisions it gets
    learn_from_gen0 = bool(pcfg.get("learn_from_gen0", False))
    parent_disc = float(pcfg.get("window_discount", 0.8))
    # ADR-E26: the parent gets ONE gradient step per generation in the old code (2 per run). Per-window
    # actor-critic gives one step per window (~90-200 per run).
    parent_mode = pcfg.get("update_mode", "per_generation")      # per_generation | per_window
    parent_ent_coef = float(pcfg.get("entropy_coef", 1e-2))
    log_std_min = float(np.log(float(pcfg.get("log_std_min", 0.15))))
    log_std_max = float(np.log(float(pcfg.get("log_std_max", 0.9))))
    adv_rms = {"m": 0.0, "v": 1.0, "n": 0}                       # running normalizer for single-sample advantages
    n_parent_updates = 0
    sigma = float(acfg["mode"]["noise_std"])

    best_params, best_perf = None, -1e30
    best_parent_state, best_parent_fit, last_gen_perf = None, -1e30, None
    best_level_run = None
    per_gen, curves = [], []
    t_start = time.time()
    for g in range(G):
        gen_frac = g / max(1, G - 1)
        if (learned and best_parent_state is not None and last_gen_perf is not None
                and last_gen_perf < best_parent_fit - 0.3 * abs(best_parent_fit)):
            parent.load_state_dict(best_parent_state)
        child = ChildEmergent(acfg, world, seed * 100 + g, T, device=device)
        if dcfg.get("warm_start", "elitist") and best_params is not None:
            child.load(best_params)
        child.attach(world.reset(seed * 1000 + g))
        if learned and best_parent_state is None and g == 0:
            log(f"world on {world_device}, child on {device}")
        tracker = AffectiveTracker() if method == "telemetry" else None
        affect = np.zeros(AFFECT_DIM, dtype=np.float32)
        withdrawn = withdraw_after is not None and g >= int(withdraw_after)
        g_lo = 0 if learn_from_gen0 else 1
        is_learn_gen = learned and (g_lo <= g <= G - 2) and dcfg.get("explore_then_consolidate", True)
        if learned and G == 1:
            is_learn_gen = False
        parent_h = (parent.initial_state(B) if per_env else parent.initial_state()) if learned else None
        records, prev = [], None            # prev = (logp, theta, x_det, gen_frac, level)
        cur_knobs = VANILLA_KNOBS
        shape_k = SHAPE_NEUTRAL; shape_applied = SHAPE_NEUTRAL; test_levels = []
        sh_stats = dict(flipped=[], other=[])            # mechanism check: shaping vs (privileged) time since flip
        gen_best_perf, gen_best_snap = -1e30, child.snapshot()
        window_levels, gen_log = [], []
        curve_every = max(W, U // 10)
        steps_axis, perf_axis = [], []
        _m = lambda v: float(v.float().mean()) if torch.is_tensor(v) else float(v)
        for u in range(U):
            if u % W == 0:                                   # ---- window start: parent commits
                if method == "emergent":
                    x, theta = child.parent_input_per_env() if per_env else child.parent_input()
                elif method == "telemetry":
                    x, theta = torch.as_tensor(affect), None
                else:
                    x, theta = None, None
                # sender update for the PREVIOUS window (one-step bootstrapped advantage, math/03)
                if prev is not None and is_learn_gen:
                    logp_p, theta_p, x_p, gf_p, R_p = prev
                    if per_env:
                        with torch.no_grad():
                            v_next = baseline(x.detach(), gen_frac); v_cur = baseline(x_p, gf_p)
                        adv_raw_v = torch.as_tensor(R_p, dtype=torch.float32) + gamma_p * v_next - v_cur
                        adv_raw = float(adv_raw_v.mean())
                    else:
                        with torch.no_grad():
                            v_next = float(baseline(x.detach(), gen_frac)); v_cur = float(baseline(x_p, gf_p))
                        adv_raw = R_p + gamma_p * v_next - v_cur
                    # normalize single-sample advantages by their own running scale (Welford)
                    adv_rms["n"] += 1
                    d = adv_raw - adv_rms["m"]; adv_rms["m"] += d / adv_rms["n"]
                    adv_rms["v"] += d * (adv_raw - adv_rms["m"])
                    sd = (adv_rms["v"] / max(1, adv_rms["n"] - 1)) ** 0.5 if adv_rms["n"] > 2 else 1.0
                    adv = adv_raw / max(sd, 1e-6)
                    if per_env:                       # (B,) advantages, standardised across envs
                        a_v = adv_raw_v.detach()
                        adv_vec = (a_v - a_v.mean()) / (a_v.std() + 1e-6)
                    #(1) sender gradient into the child's mode module (emergent only)
                    obj = -(adv_vec * logp_p).mean() if per_env else -adv * logp_p
                    if method == "emergent" and theta_p is not None:
                        grads = torch.autograd.grad(obj, list(theta_p.values()),
                                                    retain_graph=True, allow_unused=True)
                        child.apply_sender_grads([{n: gr for n, gr in zip(theta_p.keys(), grads)}], comm_coef)
                    #(2) parent actor-critic step, once per window (ADR-E26)
                    if parent_mode == "per_window":
                        loss = obj - parent_ent_coef * parent.policy_entropy()
                        parent_opt.zero_grad(); loss.backward()
                        torch.nn.utils.clip_grad_norm_(parent.parameters(), 1.0)
                        parent_opt.step()
                        with torch.no_grad():
                            parent.log_std.clamp_(log_std_min, log_std_max)
                        vpred = baseline(x_p, gf_p)
                        tgt = (torch.as_tensor(R_p, dtype=torch.float32) + gamma_p * v_next) if per_env \
                              else torch.tensor(float(R_p + gamma_p * v_next))
                        vloss = F.mse_loss(vpred, tgt.detach())
                        baseline_opt.zero_grad(); vloss.backward(); baseline_opt.step()
                        n_parent_updates += 1
                    prev = None
                if learned:
                    if is_learn_gen:
                        xin = x + sigma * torch.randn(x.shape) if method == "emergent" else x
                        cur_knobs, logp, _, parent_h = parent.sample(xin, gen_frac, parent_h)
                        cur_win = (logp, theta, x.detach().clone(), gen_frac)
                    else:
                        cur_knobs, parent_h = parent.act(x.detach(), gen_frac, parent_h)
                        cur_win = None
                    if sh_mode:                                # the parent's output is the world, not the knobs
                        shape_k, cur_knobs = cur_knobs, None
                elif method == "random_parent":
                    cur_knobs, _ = randp.act()
                elif sched is not None:                        # searched schedule (ADR-E27)
                    f = gen_frac
                    cur_knobs = tuple(float(sched[k][0] + (sched[k][1] - sched[k][0]) * f)
                                      for k in ("ent", "lr", "gamma"))
                    cur_knobs = cur_knobs + (float(sched["eta"][0] + (sched["eta"][1] - sched["eta"][0]) * f)
                                             if "eta" in sched else eta_default,)
                elif fixed_knobs is not None:                  # diagnostic arms: is there ANY headroom?
                    cur_knobs = tuple(fixed_knobs)
                elif anneal is not None:                       # scheduled entropy: headroom in the SCHEDULE?
                    e0, e1 = anneal
                    cur_knobs = (e0 + (e1 - e0) * gen_frac, 1.0, 0.99)
                else:
                    cur_knobs = VANILLA_KNOBS
                if sh_mode:
                    # "life": each generation is a fresh life and replays the schedule over its age (math/09)
                    f = (u / U) if pcfg.get("schedule_over") == "life" else gen_frac
                    cur_knobs = tuple(float(sched[k][0] + (sched[k][1] - sched[k][0]) * f) for k in ("ent", "lr", "gamma")) \
                        + ((float(sched["eta"][0] + (sched["eta"][1] - sched["eta"][0]) * f) if "eta" in sched else eta_default),)
                    if sh_mode == "random":
                        shape_k = shaper_rand.act(B)
                    elif sh_mode == "fixed":
                        shape_k = sh_fixed
                    elif sh_mode == "none":
                        shape_k = SHAPE_NEUTRAL
                    test_levels = []
                window_levels = []
            knobs4 = (tuple(cur_knobs) + (eta_default,)) if len(cur_knobs) == 3 else tuple(cur_knobs)
            if withdrawn:                                  # ADR-E34: parent silent; child on its own
                would_have = knobs4
                knobs4 = tuple(VANILLA_KNOBS) if len(VANILLA_KNOBS) == 4 else tuple(VANILLA_KNOBS) + (eta_default,)
                cur_knobs = knobs4
            if learn_eta_only and sched is not None and learned:
                f = gen_frac
                knobs4 = tuple(float(sched[k][0] + (sched[k][1] - sched[k][0]) * f)
                               for k in ("ent", "lr", "gamma")) + (knobs4[3],)   # eta from the parent
            ent, lr_s, gam, eta_o = knobs4
            cur_knobs = knobs4
            if sh_mode:                                        # lesson: shaped world ; test: the real one
                in_lesson = (u % W) < sh_lesson
                if in_lesson:
                    k_now = shape_k
                    if sh_mode == "oracle":                    # privileged upper bound (math/06 Prop 2)
                        near = (world.since_flip < sh_oracle_H).float()
                        k_now = tuple(near * v for v in sh_oracle_k)
                    world.set_shaping(*k_now)
                    shape_applied = k_now
                    kv = torch.stack([torch.as_tensor(v, dtype=torch.float32).expand(B) for v in k_now], 1)
                    nf = (world.since_flip < sh_oracle_H)
                    if nf.any(): sh_stats["flipped"].append(kv[nf].mean(0))
                    if (~nf).any(): sh_stats["other"].append(kv[~nf].mean(0))
                elif (u % W) == sh_lesson:
                    world.clear_gifts(); world.set_shaping(*SHAPE_NEUTRAL)
                    shape_applied = SHAPE_NEUTRAL
            st = child.update(world, ent, lr_s, gam, eta_obj=eta_o, w_damage=w_damage_cfg)
            global_update += 1
            window_levels.append(st["level"])
            if sh_mode and (u % W) >= sh_lesson + sh_washout:
                test_levels.append(child.window_level_per_env())
            wb.log_update(global_update, g, st, [_m(v) for v in cur_knobs])
            if tracker is not None:
                tracker.update_returns([st["level"]])
                affect = tracker.compute(st["entropy"], N_ACTIONS, st["value_loss"])
            if u % 5 == 0:
                gen_log.append(dict(u=u, **{k: st[k] for k in ("level", "deaths", "contacts", "ate", "entropy", "body_loss", "value_loss", "kl", "clipfrac", "policy_loss", "grad_norm", "mean_life_at_death", "plan_depth", "unc_view")},
                                    knobs=[_m(v) for v in cur_knobs], knob_spread=float(st.get("knob_spread", 0.0)),
                                    **({"shape": [_m(v) for v in shape_applied], "flips": st.get("flips", 0), "gifts": st.get("gifts", 0)} if sh_mode else {})))
                log(f"  g{g} u{u:4d} level={st['level']:+.3f} deaths={st['deaths']:3d} contacts={st['contacts']:3d} ate={st['ate']:4d} "
                    f"H={st['entropy']:.3f} body={st['body_loss']:.4f} knobs=({_m(ent):.3f},{_m(lr_s):.2f},{_m(gam):.3f}) "
                    f"spread={st.get('knob_spread', 0.0):.4f}")
            if (u + 1) % W == 0 and is_learn_gen and cur_win is not None:   # ---- window end: reward
                level = child.window_level_per_env() if per_env else float(np.mean(window_levels))
                if sh_mode:                                 # math/06 Prop 3: reward = TEST phase only
                    level = torch.stack(test_levels).mean(0)
                if per_env:
                    reward = level                          # (B,) each child scored on its own outcome
                elif best_level_run is None:
                    reward, best_level_run = level, level
                else:
                    reward = level + float(pcfg["record_bonus"]) * max(0.0, level - best_level_run)
                    best_level_run = max(best_level_run, level)
                records.append((cur_win[0], cur_win[2], cur_win[3], reward))
                prev = (cur_win[0], cur_win[1], cur_win[2], cur_win[3], reward)
                wb.log_window(global_update, g, _m(reward), _m(level), [_m(v) for v in cur_knobs])
            if (u + 1) % curve_every == 0:
                ev = child.evaluate(eval_world, n_rollouts=1, greedy=False, seed=seed + u)
                if ev["level"] > gen_best_perf:
                    gen_best_perf, gen_best_snap = ev["level"], child.snapshot()
                steps_axis.append((u + 1) * T * B); perf_axis.append(ev["level"])
        # ---- generation end
        if prev is not None and is_learn_gen:                               # last window: no bootstrap
            logp_p, theta_p, x_p, gf_p, R_p = prev
            sd_l = max((adv_rms["v"] / max(1, adv_rms["n"] - 1)) ** 0.5, 1e-6)
            with torch.no_grad():
                if per_env:
                    a_v = (torch.as_tensor(R_p, dtype=torch.float32) - baseline(x_p, gf_p)).detach()
                    adv_vec = (a_v - a_v.mean()) / (a_v.std() + 1e-6)
                    adv = float(a_v.mean()) / sd_l
                else:
                    adv = (R_p - float(baseline(x_p, gf_p))) / sd_l
            obj = -(adv_vec * logp_p).mean() if per_env else -adv * logp_p
            if method == "emergent" and theta_p is not None:
                grads = torch.autograd.grad(obj, list(theta_p.values()), retain_graph=True, allow_unused=True)
                child.apply_sender_grads([{n: gr for n, gr in zip(theta_p.keys(), grads)}], comm_coef)
            if parent_mode == "per_window":
                loss = obj - parent_ent_coef * parent.policy_entropy()
                parent_opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(parent.parameters(), 1.0); parent_opt.step()
                with torch.no_grad():
                    parent.log_std.clamp_(log_std_min, log_std_max)
                n_parent_updates += 1
        diag = {}
        if is_learn_gen and records and parent_mode == "per_generation":
            diag = reinforce_parent_generation(parent, parent_opt, baseline, baseline_opt, records, disc=parent_disc)
        elif is_learn_gen and parent_mode == "per_window":
            diag = dict(parent_updates=float(n_parent_updates), parent_windows=float(len(records)),
                        per_env=bool(per_env),
                        parent_log_std=[float(v) for v in parent.log_std.detach()],
                        parent_mean_window_reward=float(np.mean([_m(r[3]) for r in records])) if records else 0.0)
        ev = child.evaluate(eval_world, n_rollouts=2, greedy=False, seed=seed + 7)   # same world every generation (OBS 5.33)
        if ev["level"] > gen_best_perf:
            gen_best_perf, gen_best_snap = ev["level"], child.snapshot()
        if sh_mode:   # does shaping track the hidden flips? (it can only know them through z)
            diag = dict(diag, shape_flipped=(torch.stack(sh_stats["flipped"]).mean(0).tolist() if sh_stats["flipped"] else None),
                        shape_other=(torch.stack(sh_stats["other"]).mean(0).tolist() if sh_stats["other"] else None))
        per_gen.append(dict(gen=g, perf=gen_best_perf, final_eval=ev, parent=diag, log=gen_log, withdrawn=bool(withdrawn)))
        curves.append(dict(steps=steps_axis, perf=perf_axis))
        wb.log_generation(global_update, g, gen_best_perf, ev, diag)
        log(f"gen {g} done: best_level={gen_best_perf:+.4f} final_eval={ev} parent={ {k: v for k, v in diag.items() if k != 'parent_log_std'} } "
            f"elapsed={time.time() - t_start:.0f}s")
        if learned and gen_best_perf > best_parent_fit:
            best_parent_fit = gen_best_perf
            best_parent_state = OrderedDict((k, v.detach().cpu().clone()) for k, v in parent.state_dict().items())
        last_gen_perf = gen_best_perf
        if gen_best_perf > best_perf:
            best_params, best_perf = gen_best_snap, gen_best_perf
    # ---- deploy + traces
    if learned and best_parent_state is not None:
        parent.load_state_dict(best_parent_state)
    child = ChildEmergent(acfg, world, seed * 100 + G, T, device=device)
    child.load(best_params)
    child.attach(world.reset(seed * 1000 + G))
    deployed = child.evaluate(eval_world, n_rollouts=max(2, trace_rollouts), greedy=False,
                              with_traces=trace_rollouts > 0, seed=seed + 999)
    traces = deployed.pop("traces", None)
    wb.log_final(global_update, deployed)
    res = dict(method=method, seed=seed, n_params=child.n_params, parent_updates=n_parent_updates, per_gen=[{k: v for k, v in pg.items() if k != "log"} for pg in per_gen],
               wandb_run=(wb.run.url if wb.run is not None and hasattr(wb.run, "url") else None),
               logs=[pg["log"] for pg in per_gen], curves=curves, deployed=deployed, best_perf=best_perf,
               seconds=round(time.time() - t_start, 1), config=dict(B=B, T=T, G=G, U=U, W=W))
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        json.dump(res, open(Path(out_dir) / f"{method}_seed{seed}.json", "w"), indent=1, default=float)
        if traces is not None:
            np.savez_compressed(Path(out_dir) / f"{method}_seed{seed}_traces.npz", **traces)
        torch.save(dict(child=best_params, parent=(parent.state_dict() if learned else None)),
                   Path(out_dir) / f"{method}_seed{seed}.pt")
    res["_wb"] = wb          # the sweep runner logs criteria/probes into the same run, then finishes it
    return res
