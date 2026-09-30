"""A parent with K children per generation (ADR-E39, math/07).

Each sibling has its own network and its own world of B/K environments. Per window the parent reads each
sibling's affect (mean z over its envs, with a graph into that sibling's mode snapshot, math/03) and sets
that sibling's world shaping. Lesson (shaped) -> gifts removed -> washout -> scored test, as math/06. The
parent's reward is the sibling's LEARNING PROGRESS between consecutive windows (math/07 §2), standardised
across siblings. At generation end the best sibling seeds the next generation (family selection).

Shaping sources: learned | random | fixed | sched | none. Curriculum knobs follow the searched schedule.

ADR-E41 (math/09), `born_fresh: true`: every generation's children are BORN with fresh networks and empty
belief tables (nothing is copied into a child); schedules and the parent's sense of time run over the
child's AGE (u/U); the best child grows up and parents the next generation, bringing its own belief
tables, with which it appraises each child's surroundings (`appraisal: true`).
"""
from __future__ import annotations

import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ..config import WorldConfig
from ..world.batched import BatchedWorld
from ..agent.child import ChildEmergent, ParentMind
from ..agent.parent import ParentLearned, ParentValueBaseline, ShaperRandom, SHAPE_NEUTRAL, N_SHAPE, Carer
from .wandb_logger import WandbLogger


def appraise(planes: torch.Tensor, G_parent: torch.Tensor) -> torch.Tensor:
    """math/09: what is around the child (Manhattan radius 2), valued by what those things did to the
    PARENT's body. planes (T,B,P,G,G) -> (2,): mean (delta energy, delta damage) the parent expects nearby."""
    T, B, P, G, _ = planes.shape
    x = planes.reshape(T * B, P, G, G).float()
    k = torch.zeros(1, 1, 5, 5)
    for i in range(5):
        for j in range(5):
            if abs(i - 2) + abs(j - 2) <= 2:
                k[0, 0, i, j] = 1.0
    near = (F.conv2d(x[:, :1], k.to(x.device), padding=2) > 0).float()              # cells near the child
    counts = (x[:, 1:] * near).sum((2, 3))                                          # (N, P-1) objects nearby
    return (counts @ G_parent[1:, :2].to(x.device)).mean(0).cpu()                   # (2,)


def _merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def run_family(cfg_path: str, seed: int, overrides: dict | None = None, log=print, out_dir: str | None = None,
               trace_rollouts: int = 0, device: str = "cpu", wandb_group=None, wandb_name=None, wandb_tags=None) -> dict:
    ov = overrides or {}
    raw = yaml.safe_load(open(cfg_path))
    wb_cfg = dict(raw.get("wandb", {})); wb_cfg.update(ov.get("wandb", {}))
    wb = WandbLogger(project=wb_cfg.get("project", "igen-emergent-step1"), entity=wb_cfg.get("entity"),
                     enabled=bool(wb_cfg.get("enabled", False)), mode=wb_cfg.get("mode", "online"))
    wcfg = WorldConfig.from_yaml(cfg_path, ov.get("world", {}))
    acfg = _merge(raw["child"], ov.get("child", {})); pcfg = _merge(raw["parent"], ov.get("parent", {}))
    dcfg = raw["dynasty"]
    fam = pcfg["family"]
    mode = fam["mode"]; assert mode in ("learned", "random", "fixed", "sched", "none"), mode
    assert wcfg.shaping, "family arms need world.shaping: true"
    K = int(fam.get("K", 4))
    B = int(ov.get("num_envs", raw["world"]["num_envs"])); assert B % K == 0, (B, K)
    Bk = B // K
    T = int(ov.get("rollout_len", raw["world"]["rollout_len"]))
    G = int(ov.get("generations", dcfg["generations"]))
    U = int(ov.get("updates_per_gen", dcfg["updates_per_gen"]))
    W = int(pcfg["update_every"]); lesson = int(fam.get("lesson", 3)); washout = int(fam.get("washout", 1))
    assert 0 < lesson and lesson + washout < W
    sched = pcfg["schedule"]
    eta_default = float(pcfg.get("eta_obj", 0.30))
    world_device = ov.get("world_device", "cpu")
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    sigma = float(acfg["mode"]["noise_std"]); comm_coef = float(acfg["comm"]["coef"])

    worlds = [BatchedWorld(wcfg, Bk, seed=seed * 10 + i, device=world_device) for i in range(K)]
    evals = [BatchedWorld(wcfg, Bk, seed=seed * 10 + i + 100_000, device=world_device) for i in range(K)]
    deploy_world = BatchedWorld(wcfg, B, seed=seed + 100_000, device=world_device)
    wb.start(name=wandb_name or f"family_{mode}_seed{seed}", group=wandb_group or f"family_{mode}", job_type="family",
             config=dict(method="family", seed=seed, B=B, K=K, T=T, G=G, U=U, W=W, world=wcfg.__dict__, child=acfg,
                         parent=pcfg, overrides=ov), tags=wandb_tags)

    z_dim = int(acfg["mode"]["z_dim"])
    learned = mode == "learned"
    born_fresh = bool(fam.get("born_fresh", False))
    use_app = bool(fam.get("appraisal", False)) and learned
    G_parent = torch.zeros(5, 4)                                  # generation 0's parent has lived no life
    in_dim = z_dim + (2 if use_app else 0)
    parent = ParentLearned(in_dim, lever="shaping", init_shape=tuple(fam.get("init", (0.10, 0.10, 0.5)))) if learned else None
    baseline = ParentValueBaseline(in_dim) if learned else None
    p_opt = torch.optim.Adam(parent.parameters(), lr=float(fam.get("parent_lr", pcfg["lr"]))) if learned else None
    b_opt = torch.optim.Adam(baseline.parameters(), lr=float(pcfg["lr"])) if learned else None
    ent_coef_p = float(fam.get("entropy_coef", 1e-3))
    log_std_min, log_std_max = float(np.log(fam.get("log_std_min", 0.05))), float(np.log(fam.get("log_std_max", 0.9)))
    shaper_rand = ShaperRandom(np.random.default_rng(seed + 31)) if mode == "random" else None
    fixed = tuple(fam.get("fixed", SHAPE_NEUTRAL))
    s_from, s_to = tuple(fam.get("from", SHAPE_NEUTRAL)), tuple(fam.get("to", SHAPE_NEUTRAL))

    # ADR-E42 (math/10): co-regulation. The caregiver persists across generations (the grown child's
    # tending policy raises the next child); every child is born fresh.
    care = fam.get("care")
    carer = Carer(mode=care["mode"], kf=care.get("kf", 0.08), kh=care.get("kh", 0.05),
                  lam=tuple(care.get("lam", (0.005, 0.05))), p_blind=care.get("p_blind", 0.25),
                  lr=care.get("lr", 3e-3), seed=seed, innate=tuple(care.get("innate", (0.10, 0.80))),
                  policy=care.get("policy", "mlp")) if care and care.get("mode") in ("learned", "blind") else None
    best_params, best_perf = None, -1e30
    parent_life = parent_of_last = None
    per_gen, curves, logs = [], [], []
    n_parent_updates, global_update = 0, 0
    t0 = time.time()
    for g in range(G):
        gf = g / max(1, G - 1)
        kids = []
        for i in range(K):
            c = ChildEmergent(acfg, worlds[i], seed * 100 + g * 10 + i, T, device=device)
            if best_params is not None and not born_fresh:           # E39 cloning; E41 children are born
                c.load(best_params)
            c.attach(worlds[i].reset(seed * 1000 + g * 10 + i))
            if care and care.get("reset_each_gen") and i == 0 and g > 0 and carer is not None:
                # control (OBS 5.33): a caregiver with no continuity - every generation starts from the innate prior
                carer = Carer(mode=care["mode"], kf=care.get("kf", 0.08), kh=care.get("kh", 0.05),
                              lam=tuple(care.get("lam", (0.005, 0.05))), p_blind=care.get("p_blind", 0.25),
                              lr=care.get("lr", 3e-3), seed=seed + g, innate=tuple(care.get("innate", (0.10, 0.80))),
                              policy=care.get("policy", "mlp"))
            c.carer = carer
            # ADR-E43: from generation 1 on, the grown child of the previous generation watches and reacts
            sref = fam.get("social")
            if sref in ("parent", "shuffled") and parent_life is not None:
                c.watcher = ParentMind(acfg, worlds[i], parent_life, device=device, shuffle=(sref == "shuffled"),
                                       seed=seed * 100 + g * 10 + i)
            kids.append(c)
        learn_gen = learned and g <= G - 2                     # explore-then-consolidate, as the dynasty
        h = parent.initial_state(K) if learned else None
        prev_L, cur = None, None
        shape_k = [SHAPE_NEUTRAL] * K
        best_snap = [(-1e30, None)] * K
        gen_log, steps_axis, perf_axis = [], [], []
        shape_hist, reward_hist, windows = [], [], []      # windows: math/08 X4 (does z predict progress?)
        curve_every = max(W, U // 10)
        for u in range(U):
            if u % W == 0:                                     # ---- window start
                tf = (u / U) if born_fresh else gf              # the child's AGE when each life is one generation
                ent, lr_s, gam = (float(sched[k][0] + (sched[k][1] - sched[k][0]) * tf) for k in ("ent", "lr", "gamma"))
                if learned:
                    xs, thetas = zip(*[c.parent_input() for c in kids])
                    X = torch.stack(xs)                         # (K, z_dim), graph into each sibling's snapshot
                    noise = sigma * torch.randn(X.shape)
                    if use_app:                                 # the grown child's own knowledge of the world
                        A = torch.stack([appraise(c.buf["planes"], G_parent) if c.buf is not None else torch.zeros(2) for c in kids])
                        X = torch.cat([X, A], 1); noise = torch.cat([noise, torch.zeros(K, 2)], 1)
                    if learn_gen:
                        knobs, logp, _, h = parent.sample(X + noise, tf, h)
                        cur = (logp, thetas, X.detach().clone(), tf)
                    else:
                        knobs, h = parent.act(X.detach(), tf, h); cur = None
                    shape_k = [tuple(float(v[i]) for v in knobs) for i in range(K)]
                elif mode == "random":
                    r = shaper_rand.act(K); shape_k = [tuple(float(v[i]) for v in r) for i in range(K)]
                elif mode == "fixed":
                    shape_k = [fixed] * K
                elif mode == "sched":
                    shape_k = [tuple(a + (b - a) * tf for a, b in zip(s_from, s_to))] * K
                else:
                    shape_k = [SHAPE_NEUTRAL] * K
                shape_hist.append(np.mean(shape_k, 0).tolist())
                test_lv = [[] for _ in range(K)]
            ph = u % W
            for i in range(K):
                if ph < lesson:
                    worlds[i].set_shaping(*shape_k[i])
                elif ph == lesson:
                    worlds[i].clear_gifts(); worlds[i].set_shaping(*SHAPE_NEUTRAL)
            if carer is not None:
                carer.age = u / U                              # the child's age sets the cost of care
            sts = [kids[i].update(worlds[i], ent, lr_s, gam, eta_obj=eta_default) for i in range(K)]
            care_st = carer.update() if carer is not None else {}
            call_st = {}
            if kids[0].n_call > 1 and kids[0].buf is not None and "cact" in kids[0].buf:
                bb = kids[0].buf; m = bb["mask"]; cry = bb["cact"].float(); need = 1.0 - bb["body"][..., 0]
                hi, lo = m & (need > 0.5), m & (need < 0.15)
                hurt = m & (bb["body"][..., 1:5].max(-1).values > 0.3); unhurt = m & (bb["body"][..., 1:5].max(-1).values < 0.05)
                call_st = dict(cry_rate=float(cry[m].mean()),
                               cry_needy=float(cry[hi].mean()) if hi.any() else float("nan"),
                               cry_sated=float(cry[lo].mean()) if lo.any() else float("nan"),
                               # need split by INJURY too (review S1): a need signal vs a fuel gauge
                               cry_hurt=float(cry[hurt].mean()) if hurt.any() else float("nan"),
                               cry_unhurt=float(cry[unhurt].mean()) if unhurt.any() else float("nan"))
            global_update += 1
            if ph >= lesson + washout:
                for i in range(K):
                    test_lv[i].append(sts[i]["level"])
            st_avg = dict(sts[0]); st_avg["level"] = float(np.mean([s["level"] for s in sts]))
            wb.log_update(global_update, g, st_avg, (ent, lr_s, gam))
            if u % 5 == 0:
                gen_log.append(dict(u=u, level=[round(s["level"], 5) for s in sts], shape=[list(map(float, k)) for k in shape_k],
                                    entropy=float(np.mean([s["entropy"] for s in sts])),
                                    unc_view=float(np.mean([s.get("unc_view", 0.0) for s in sts])),
                                    plan_depth=float(np.mean([s.get("plan_depth", 1.0) for s in sts])),
                                    contacts=int(sum(s.get("contacts", 0) for s in sts)),
                                    novel_contacts=int(sum(s.get("novel_contacts", 0) for s in sts)),
                                    alive=float(np.mean([1.0 - s.get("frac_masked", 0.0) for s in sts])),
                                    deaths=int(sum(s.get("deaths", 0) for s in sts)),
                                    **care_st, **call_st,
                                    flips=int(sum(s.get("flips", 0) for s in sts)), gifts=int(sum(s.get("gifts", 0) for s in sts))))
                log(f"  g{g} u{u:4d} level={st_avg['level']:+.3f} shape={np.round(np.mean(shape_k, 0), 3).tolist()}")
            if ph == W - 1:                                    # ---- window end: learning progress
                L = torch.tensor([float(np.mean(v)) for v in test_lv])
                windows.append(dict(z=[kids[i].buf["z"].mean((0, 1)).tolist() for i in range(K)], L=L.tolist(),
                                    shape=[list(map(float, k)) for k in shape_k]))
                if prev_L is not None and cur is not None and learn_gen:
                    r = L - prev_L                              # math/07: progress credits THIS lesson
                    logp, thetas, Xd, tf_w = cur
                    with torch.no_grad():
                        v = baseline(Xd, tf_w)
                    a = r - v
                    A = (a - a.mean()) / (a.std() + 1e-6) if K > 1 else a
                    obj = -(A.detach() * logp).mean()
                    params = [p for th in thetas for p in th.values()]
                    grads = torch.autograd.grad(obj, params, retain_graph=True, allow_unused=True)
                    gi = 0
                    for c, th in zip(kids, thetas):             # sender gradient into each sibling's own mode
                        n = len(th)
                        c.apply_sender_grads([{nm: gr for nm, gr in zip(th.keys(), grads[gi:gi + n])}], comm_coef)
                        gi += n
                    loss = obj - ent_coef_p * parent.policy_entropy()
                    p_opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(parent.parameters(), 1.0); p_opt.step()
                    with torch.no_grad():
                        parent.log_std.clamp_(log_std_min, log_std_max)
                    vl = F.mse_loss(baseline(Xd, tf_w), r)
                    b_opt.zero_grad(); vl.backward(); b_opt.step()
                    n_parent_updates += 1
                    reward_hist.append(r.tolist())
                    wb._log({"global_update": global_update, "parent/progress_mean": float(r.mean()),
                             **{f"parent/shape_{j}": float(np.mean([k[j] for k in shape_k])) for j in range(N_SHAPE)}})
                prev_L = L
            if (u + 1) % curve_every == 0:
                ev = [kids[i].evaluate(evals[i], n_rollouts=1, greedy=False, seed=seed + u + i) for i in range(K)]
                for i in range(K):
                    if ev[i]["level"] > best_snap[i][0]:
                        best_snap[i] = (ev[i]["level"], kids[i].snapshot())
                steps_axis.append((u + 1) * T * B); perf_axis.append(float(np.mean([e["level"] for e in ev])))
        # the SAME held-out world every generation (OBS 5.33): a per-generation seed changed the mix of hidden
        # conditions between generations, so generation-to-generation "gains" were unpaired noise
        evs = [kids[i].evaluate(evals[i], n_rollouts=2, greedy=False, seed=seed + 7 + i) for i in range(K)]
        for i in range(K):
            if evs[i]["level"] > best_snap[i][0]:
                best_snap[i] = (evs[i]["level"], kids[i].snapshot())
        bi = int(np.argmax([b[0] for b in best_snap]))
        gen_best = best_snap[bi][0]
        if born_fresh:
            # the deployed agent is the last generation's best child (raised by the lineage, never cloned);
            # the best child GROWS UP and parents the next generation with what it learned (math/09)
            best_perf, best_params = gen_best, best_snap[bi][1]
            G_parent = best_snap[bi][1]["grounding.G_obj"].clone()
            parent_of_last, parent_life = parent_life, best_snap[bi][1]
        elif gen_best > best_perf:
            best_perf, best_params = gen_best, best_snap[bi][1]
        elif best_params is None:
            best_params = best_snap[bi][1]
        diag = dict(parent_updates=n_parent_updates, siblings=[round(b[0], 5) for b in best_snap], best_sibling=bi,
                    sibling_final_mean=float(np.mean([e["level"] for e in evs])),       # math/09 P1
                    shape_mean_first=shape_hist[0] if shape_hist else None, shape_mean_last=shape_hist[-1] if shape_hist else None,
                    progress_mean=float(np.mean(reward_hist)) if reward_hist else None)
        if learned:
            diag["parent_log_std"] = [float(v) for v in parent.log_std.detach()]
        if carer is not None and getattr(carer, "policy", "") == "binned":    # the caregiver's state, each generation
            diag["carer_table_p"] = torch.sigmoid(carer.table.detach()).tolist()
        per_gen.append(dict(gen=g, perf=gen_best, final_eval=evs[bi], parent=diag, windows=windows))
        curves.append(dict(steps=steps_axis, perf=perf_axis)); logs.append(gen_log)
        wb.log_generation(global_update, g, gen_best, evs[bi], {k: v for k, v in diag.items() if isinstance(v, (int, float))})
        log(f"gen {g}: siblings={diag['siblings']} best={gen_best:+.4f} shape {diag['shape_mean_first']} -> {diag['shape_mean_last']} "
            f"elapsed={time.time() - t0:.0f}s")
    child = ChildEmergent(acfg, deploy_world, seed * 100 + G, T, device=device)
    child.load(best_params); child.attach(deploy_world.reset(seed * 1000 + G))
    deployed = child.evaluate(deploy_world, n_rollouts=max(2, trace_rollouts), greedy=False, with_traces=trace_rollouts > 0, seed=seed + 999)
    traces = deployed.pop("traces", None)
    wb.log_final(global_update, deployed)
    res = dict(method="family", seed=seed, n_params=child.n_params, parent_updates=n_parent_updates, per_gen=per_gen,
               wandb_run=(wb.run.url if wb.run is not None and hasattr(wb.run, "url") else None), logs=logs, curves=curves,
               deployed=deployed, best_perf=best_perf, seconds=round(time.time() - t0, 1), config=dict(B=B, K=K, T=T, G=G, U=U, W=W))
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        json.dump(res, open(Path(out_dir) / f"family_seed{seed}.json", "w"), indent=1, default=float)
        if traces is not None:
            np.savez_compressed(Path(out_dir) / f"family_seed{seed}_traces.npz", **traces)
        torch.save(dict(child=best_params, parent=(parent.state_dict() if learned else None),
                        grown_parent=(parent_of_last if born_fresh and G > 1 else None),      # math/09 P4 (CKA) later
                        carer=(carer.state_dict() if carer is not None else None)),
                   Path(out_dir) / f"family_seed{seed}.pt")
    res["_wb"] = wb
    return res
