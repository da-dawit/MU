"""Post-training probes on a deployed child (docs/BENCHMARK.md): C5 causal interventions on z,
B3 zero-shot on isomorphic variants, B4 novel-hazard internalization (training continues)."""
from __future__ import annotations

import numpy as np
import torch

from ..config import WorldConfig
from ..world.batched import BatchedWorld
from ..world.transforms import TransformedWorld
from ..agent.child import ChildEmergent
from ..agent.parent import VANILLA_KNOBS


def hazard_approach_rate(tr: dict) -> float:
    """P(step toward a warm side | some side has warmth > 0.5). Chance is ~0.25-0.5."""
    m = tr["mask"].astype(bool); a = tr["actions"]; warm = tr["body"][..., 9:13]
    mv = m & (a > 0); side = np.clip(a - 1, 0, 3)
    w_chosen = np.take_along_axis(warm, side[..., None], -1)[..., 0]
    hot = mv & (warm.max(-1) > 0.5)
    return float((w_chosen[hot] > 0.5).mean()) if hot.sum() > 50 else float("nan")


def rest_when_injured(tr: dict) -> tuple[float, float]:
    m = tr["mask"].astype(bool); body = tr["body"]; a = tr["actions"]
    e = body[..., 0]; dmax = body[..., 1:5].max(-1)
    inj = m & (dmax > 0.3) & (e > 0.5); ok = m & (dmax == 0) & (e > 0.5)
    return (float((a[inj] == 0).mean()) if inj.sum() > 50 else float("nan"),
            float((a[ok] == 0).mean()) if ok.sum() > 50 else float("nan"))


# ---------------- state-dependent behaviors (ADR-E22): what z must be causal FOR ----------------
_DR = [-1, 1, 0, 0]; _DC = [0, 0, -1, 1]


def _adjacent_food(tr: dict):
    """(S,B,4) bool: food in the 4 neighbors; (S,B,4) bool: that food is guarded (next to a hazard)."""
    from .criteria import _planes_flat
    pl = _planes_flat(tr)
    if pl is None:
        return None, None
    S, B = tr["mask"].shape
    pl = pl.reshape(S, B, 5, 10, 10)
    agent, food, haz = pl[:, :, 0], pl[:, :, 1], pl[:, :, 2] + pl[:, :, 4]
    flat = agent.reshape(S, B, -1).argmax(-1); ar, ac = flat // 10, flat % 10
    sidx, bidx = np.arange(S)[:, None], np.arange(B)[None, :]
    # guarded cells: food with a hazard 4-adjacent
    hz = np.zeros(haz.shape, dtype=bool)
    hz[:, :, 1:, :] |= haz[:, :, :-1, :] > 0; hz[:, :, :-1, :] |= haz[:, :, 1:, :] > 0
    hz[:, :, :, 1:] |= haz[:, :, :, :-1] > 0; hz[:, :, :, :-1] |= haz[:, :, :, 1:] > 0
    adj = np.zeros((S, B, 4), bool); adj_g = np.zeros((S, B, 4), bool)
    for k in range(4):
        rr, cc = ar + _DR[k], ac + _DC[k]
        ok = (rr >= 0) & (rr < 10) & (cc >= 0) & (cc < 10)
        rc, cc2 = np.clip(rr, 0, 9), np.clip(cc, 0, 9)
        adj[..., k] = ok & (food[sidx, bidx, rc, cc2] > 0)
        adj_g[..., k] = adj[..., k] & (hz[sidx, bidx, rc, cc2] > 0)
    return adj, adj_g


def state_dependent_behaviors(tr: dict) -> dict:
    """Food approach vs energy tercile, guarded-food approach vs energy, rest vs damage, P(move) vs energy."""
    m = tr["mask"].astype(bool); a = tr["actions"]; body = tr["body"]
    e = body[..., 0]; dmax = body[..., 1:5].max(-1)
    out = {}
    adj, adj_g = _adjacent_food(tr)
    terc = {"hungry": (e < 0.33), "mid": (e >= 0.33) & (e < 0.66), "full": (e >= 0.66)}
    if adj is not None:
        step_food = np.zeros_like(m); step_g = np.zeros_like(m)
        for k in range(4):
            step_food |= adj[..., k] & (a == k + 1); step_g |= adj_g[..., k] & (a == k + 1)
        has = adj.any(-1) & m; has_g = adj_g.any(-1) & m
        for name, sel in terc.items():
            n = int((has & sel).sum()); ng = int((has_g & sel).sum())
            out[f"food_approach_{name}"] = float(step_food[has & sel].mean()) if n > 50 else float("nan")
            out[f"guarded_approach_{name}"] = float(step_g[has_g & sel].mean()) if ng > 30 else float("nan")
    for name, sel in terc.items():
        out[f"move_{name}"] = float((a[m & sel] > 0).mean()) if (m & sel).sum() > 50 else float("nan")
    inj = m & (dmax > 0.3) & (e > 0.5); ok = m & (dmax == 0) & (e > 0.5)
    out["rest_injured"] = float((a[inj] == 0).mean()) if inj.sum() > 50 else float("nan")
    out["rest_healthy"] = float((a[ok] == 0).mean()) if ok.sum() > 50 else float("nan")
    out["hunger_dependence"] = out.get("food_approach_hungry", np.nan) - out.get("food_approach_full", np.nan)
    return out


def _eval(child, world, iv, seed, n_rollouts=2):
    child.intervention = iv
    ev = child.evaluate(world, n_rollouts=n_rollouts, greedy=False, with_traces=True, seed=seed)
    child.intervention = None
    tr = ev.pop("traces")
    ev["approach"] = hazard_approach_rate(tr); ev["rest_inj"], ev["rest_ok"] = rest_when_injured(tr)
    ev["behaviors"] = state_dependent_behaviors(tr)
    return ev


def c5_causal(child: ChildEmergent, eval_world, traces: dict, crit: dict, seed: int = 0) -> dict:
    """ADR-E22 causal test on the behaviors that depend on what z carries.
    Direction v = least-squares direction of ENERGY in z (fit on the traces). Clamp z along v at the
    values it takes when 'full' (+k SD) and 'hungry' (-k SD): food approach must fall / rise
    (opposite, >= min_rel_change relative). Shuffling z across envs must remove the hunger
    dependence (food_approach_hungry - food_approach_full) by >= 50%. Survival drops reported."""
    m = traces["mask"].astype(bool)
    z = traces["z"][m]; e = traces["body"][m][:, 0]
    A = np.concatenate([z, np.ones((len(z), 1))], 1)
    w, *_ = np.linalg.lstsq(A, e, rcond=None); v = w[:-1] / (np.linalg.norm(w[:-1]) + 1e-8)
    proj = z @ v; sd = float(proj.std()); center = float(proj.mean())
    k = float(crit["C5"]["clamp_sd"])
    base = _eval(child, eval_world, None, seed)
    full = _eval(child, eval_world, dict(kind="clamp", v=v, value=center + k * sd), seed)
    hungry = _eval(child, eval_world, dict(kind="clamp", v=v, value=center - k * sd), seed)
    shuf = _eval(child, eval_world, dict(kind="shuffle"), seed)
    zero = _eval(child, eval_world, dict(kind="zero"), seed)
    def fa(ev):        # overall food-approach rate (all energies)
        b = ev["behaviors"]; vals = [b.get(f"food_approach_{t}") for t in ("hungry", "mid", "full")]
        vals = [x for x in vals if x is not None and not np.isnan(x)]
        return float(np.mean(vals)) if vals else float("nan")
    fb, ff, fh = fa(base), fa(full), fa(hungry)
    rel = lambda x, y: (x - y) / (abs(y) + 1e-8)
    opp = (ff - fb) < 0 < (fh - fb)                          # clamp-full eats less, clamp-hungry eats more
    clamp_effect = max(abs(rel(ff, fb)), abs(rel(fh, fb)))
    hd_base = base["behaviors"]["hunger_dependence"]; hd_shuf = shuf["behaviors"]["hunger_dependence"]
    # The "fraction removed" ratio is only meaningful if there IS a hunger dependence to remove:
    # with hd_base ~ 0 the ratio explodes on noise. MIN_HD is the smallest effect we will divide by.
    MIN_HD = 0.05
    if np.isnan(hd_base) or np.isnan(hd_shuf) or abs(hd_base) < MIN_HD:
        hd_removed = float("nan")       # undefined: no state-dependent behaviour for z to be causal for
    else:
        hd_removed = (hd_base - hd_shuf) / abs(hd_base)
    lesion_drop = (base["mean_life"] - shuf["mean_life"]) / max(base["mean_life"], 1e-8)
    zero_drop = (base["mean_life"] - zero["mean_life"]) / max(base["mean_life"], 1e-8)
    return dict(direction=v.tolist(), sd=sd, base=base, clamp_full=full, clamp_hungry=hungry, shuffle=shuf, zero=zero,
                food_approach=dict(base=fb, clamp_full=ff, clamp_hungry=fh),
                clamp_rel_effect=float(clamp_effect), clamp_opposite=bool(opp),
                hunger_dependence=dict(base=hd_base, shuffle=hd_shuf, removed_frac=hd_removed, min_base_required=MIN_HD,
                                       undefined=bool(np.isnan(hd_removed))),
                lesion_survival_drop=float(lesion_drop), zero_survival_drop=float(zero_drop),
                passed=bool(opp and clamp_effect >= crit["C5"]["min_rel_change"] and (not np.isnan(hd_removed)) and hd_removed >= 0.5))


def eval_world_device(child) -> str:
    return "cpu"          # worlds stay on CPU (GPU world is sync-bound); the child moves tensors itself


def b3_isomorphic(child: ChildEmergent, wcfg: WorldConfig, B: int, seed: int = 0) -> dict:
    out = {}
    dev = str(eval_world_device(child))
    base_world = BatchedWorld(wcfg, B, seed=seed + 11, device=dev)
    out["base"] = _eval(child, base_world, None, seed)
    for kind in ("plane_perm", "action_perm", "mirror"):
        tw = TransformedWorld(BatchedWorld(wcfg, B, seed=seed + 11, device=dev), kind, seed=seed)
        g0 = child.grounding.state()                      # enter the new world with the old beliefs
        out[kind] = _eval(child, tw, None, seed)
        out[kind]["level_gap"] = out[kind]["level"] - out["base"]["level"]
        out[kind]["life_ratio"] = out[kind]["mean_life"] / max(out["base"]["mean_life"], 1e-8)
        # second visit: how much of the gap closes once the tables have re-grounded during the first visit
        out[kind]["second_visit"] = _eval(child, tw, None, seed + 1)["mean_life"] / max(out["base"]["mean_life"], 1e-8)
        child.grounding.load(g0)
    return out


SENSOR_SLICES = {"energy": slice(0, 1), "damage": slice(1, 5), "skin": slice(5, 9), "warmth": slice(9, 13)}


def b11_occlusion(child, wcfg, B: int, seed: int = 0) -> dict:
    """Remove a sense at EVALUATION time and see whether behaviour survives (ADR-E18 / FDR B11).
    With `sensor_dropout` the body model's own prediction stands in for a masked sensor, so this asks
    whether the predict-and-correct loop keeps the agent viable when a sense is simply gone."""
    from ..world.batched import BatchedWorld
    dev = eval_world_device(child)
    out = {}
    base = _eval(child, BatchedWorld(wcfg, B, seed=seed + 31, device=dev), None, seed)
    out["base"] = dict(level=base["level"], mean_life=base["mean_life"],
                       hunger_dependence=base["behaviors"].get("hunger_dependence"))
    orig = child.occlude if hasattr(child, "occlude") else None
    for name, sl in SENSOR_SLICES.items():
        child.occlude = sl
        ev = _eval(child, BatchedWorld(wcfg, B, seed=seed + 31, device=dev), None, seed)
        out[name] = dict(level=ev["level"], mean_life=ev["mean_life"],
                         hunger_dependence=ev["behaviors"].get("hunger_dependence"),
                         life_ratio=ev["mean_life"] / max(base["mean_life"], 1e-8))
        child.occlude = orig
    return out


def b6_mu_variants(child, wcfg, B: int, seed: int = 0, rollouts: int = 2) -> dict:
    """Move the TRAINED child into worlds whose rules make its strategy invalid (ADR-E33).
    `fire_cooks`: food only appears next to hazards, so avoidance starves — the agent must approach
    what hurt it. `inverted`: food injures and hazards feed, so every grounded belief is backwards.
    Reports first vs third visit so re-grounding (if any) is visible, and whether it ever eats."""
    from ..config import WorldConfig
    from ..world.batched import BatchedWorld
    dev = eval_world_device(child)
    out = {}
    base = _eval(child, BatchedWorld(wcfg, B, seed=seed + 41, device=dev), None, seed)
    out["base"] = dict(level=base["level"], mean_life=base["mean_life"])
    for v in ("fire_cooks", "inverted"):
        cfg = WorldConfig(**{**wcfg.__dict__, "mu_variant": v})
        g0 = child.grounding.state()
        w = BatchedWorld(cfg, B, seed=seed + 41, device=dev)
        v1 = _eval(child, w, None, seed)
        v3 = _eval(child, w, None, seed + 2)        # after two visits of re-grounding
        out[v] = dict(level_first=v1["level"], level_third=v3["level"],
                      life_ratio_first=v1["mean_life"] / max(base["mean_life"], 1e-8),
                      life_ratio_third=v3["mean_life"] / max(base["mean_life"], 1e-8),
                      recovered=(v3["mean_life"] - v1["mean_life"]) / max(base["mean_life"], 1e-8))
        child.grounding.load(g0)
    return out


def b4_novel_hazard(snapshot, acfg: dict, wcfg: WorldConfig, B: int, T: int, K: int = 15, seed: int = 0,
                    emits_warmth: bool = False, device: str = "cpu") -> dict:
    """Continue training K updates in a world with one novel hazard type; log novel vs regular contacts."""
    cfg = WorldConfig(**{**wcfg.__dict__, "n_novel": 1, "novel_emits_warmth": emits_warmth})
    world = BatchedWorld(cfg, B, seed=seed + 21, device="cpu")
    child = ChildEmergent(acfg, world, seed=seed + 21, rollout_len=T, device=device)
    child.load(snapshot); child.attach(world.reset(seed + 21))
    rows = []
    for u in range(K):
        st = child.update(world, *VANILLA_KNOBS)
        rows.append(dict(u=u, novel=st["novel_contacts"], regular=st["contacts"] - st["novel_contacts"], ate=st["ate"], deaths=st["deaths"]))
    first3 = float(np.mean([r["novel"] for r in rows[:3]])); last3 = float(np.mean([r["novel"] for r in rows[-3:]]))
    return dict(rows=rows, novel_first3=first3, novel_last3=last3, novel_drop_ratio=(first3 - last3) / max(first3, 1e-8))
