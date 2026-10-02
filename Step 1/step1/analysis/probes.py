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


def _eval(child, world, iv, seed, n_rollouts=2, keep_beliefs=False):
    child.intervention = iv
    ev = child.evaluate(world, n_rollouts=n_rollouts, greedy=False, with_traces=True, seed=seed, keep_beliefs=keep_beliefs)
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
        out[kind] = _eval(child, tw, None, seed, keep_beliefs=True)
        out[kind]["level_gap"] = out[kind]["level"] - out["base"]["level"]
        out[kind]["life_ratio"] = out[kind]["mean_life"] / max(out["base"]["mean_life"], 1e-8)
        # second visit: how much of the gap closes once the tables have re-grounded during the first visit
        out[kind]["second_visit"] = _eval(child, tw, None, seed + 1, keep_beliefs=True)["mean_life"] / max(out["base"]["mean_life"], 1e-8)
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
        v1 = _eval(child, w, None, seed, keep_beliefs=True)
        _eval(child, w, None, seed + 1, keep_beliefs=True)          # second visit (re-grounding carries over)
        v3 = _eval(child, w, None, seed + 2, keep_beliefs=True)     # third visit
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


# ---------------- math/08 X1/X2: adaptation without learning (weights frozen) ----------------
def _step_rates(buf, G: int = 10):
    """Per step (S,B): was a hazard / food 4-adjacent, and did the child step onto it."""
    pl = buf["planes"].detach().cpu().numpy() > 0                   # (S,B,5,G,G)
    act = buf["action_id"].detach().cpu().numpy(); m = buf["mask"].detach().cpu().numpy().astype(bool)
    S, B = act.shape
    ag = pl[:, :, 0].reshape(S, B, -1).argmax(-1); ar, ac = ag // G, ag % G
    s_i, b_i = np.arange(S)[:, None], np.arange(B)[None, :]
    adj = {1: np.zeros((S, B), bool), 2: np.zeros((S, B), bool)}; went = {1: np.zeros((S, B), bool), 2: np.zeros((S, B), bool)}
    for k in range(4):
        rr, cc = ar + _DR[k], ac + _DC[k]
        ok = (rr >= 0) & (rr < G) & (cc >= 0) & (cc < G)
        r2, c2 = np.clip(rr, 0, G - 1), np.clip(cc, 0, G - 1)
        for p in (1, 2):
            here = ok & pl[s_i, b_i, p, r2, c2] & m
            adj[p] |= here; went[p] |= here & (act == k + 1)
    return adj, went


def adapt_probe(child: ChildEmergent, wcfg: WorldConfig, B: int, seed: int = 0, pre: int = 2, post: int = 6,
                bin_steps: int = 64, watcher_factory=None, conds=None) -> dict:
    """math/08 X1/X2. Normal world for `pre` rollouts, then EVERY env's meaning regime inverts (food injures,
    hazards feed) and `post` rollouts follow. No gradient step anywhere. Run twice: belief tables live, and
    tables frozen at the flip (then any recovery comes from the recurrent state / z, not the designed rule)."""
    out = {}
    g0 = child.grounding.state()
    # OBS 5.38: every poison condition has a SHAM twin (identical, the poison never arrives) so the statistic
    # can be corrected for the synchronized death/rebirth transient that the windowed level otherwise measures
    conds = list(conds) if conds is not None else ["live", "frozen", "poison_live", "poison_frozen", "poison_live_zlesion",
                                                   "sham_live", "sham_frozen", "sham_live_zlesion"]
    if watcher_factory is not None and conds is not None and "poison_live_parent" not in conds:
        conds += ["poison_live_parent", "poison_live_parent_zlesion", "poison_live_shuffled"]
    for cond in conds:
        # zlesion (thesis test): the affect channel z is zeroed for the whole probe. If emotion is USED to
        # understand the world, adapting to the poisoned food must get worse without it.
        child.intervention = {"kind": "zero"} if cond.endswith("zlesion") else None
        child.em_lesion = cond.endswith("emoff")       # math/14 P4: only the emotion -> memory link is cut
        # poison (OBS 5.27): the inversion turned out to be a windfall (hazards are plentiful and feed), so the
        # harmful change is food turning poisonous while hazards stay hazards: recovery means recovering
        cfg = WorldConfig(**{**wcfg.__dict__, "inv_switch_prob": 0.0, "shaping": False, "mu_variant": "none"})
        child.grounding.load(g0); child.grounding.frozen = False
        w = BatchedWorld(cfg, B, seed=seed + 61, device=eval_world_device(child))
        child.attach(w.reset(seed + 61))
        child.gen.manual_seed(seed + 61)          # common random numbers: every condition sees the same draws
        child.watcher = (watcher_factory(w, shuffle=cond.endswith("shuffled"))
                         if watcher_factory is not None and ("parent" in cond or "shuffled" in cond) else None)
        bufs = []
        with torch.no_grad():
            for r in range(pre + post):
                if r == pre:
                    if cond.startswith("poison"):
                        w.cfg.mu_variant = "poison"                 # food turns poisonous, now
                    elif cond.startswith("sham"):
                        pass                                        # SHAM twin: nothing changes (OBS 5.38)
                    else:
                        w.k_inv[:] = 1                              # the rules invert for everyone, now
                    child.grounding.frozen = cond.endswith("frozen")
                bufs.append(child.rollout(w))
        child.grounding.frozen = False
        D = torch.cat([b["Dtil"] for b in bufs]).cpu().numpy()        # (S,B)
        S = D.shape[0]; t_flip = pre * child.T
        lv = [-float(D[i:i + bin_steps].mean()) for i in range(0, S, bin_steps)]
        adj_w = [_step_rates(b) for b in bufs]
        adj = {p: np.concatenate([a[0][p] for a in adj_w]) for p in (1, 2)}
        went = {p: np.concatenate([a[1][p] for a in adj_w]) for p in (1, 2)}
        def rate(p, a, b):
            n = adj[p][a:b].sum(); return float(went[p][a:b].sum() / n) if n > 20 else float("nan")
        L_pre = -float(D[:t_flip].mean()); L_e = -float(D[t_flip:t_flip + 128].mean()); L_l = -float(D[-256:].mean())
        out[cond] = dict(level_bins=lv, L_pre=L_pre, L_early=L_e, L_late=L_l,
                         recovered=(L_l - L_e) / max(L_pre - L_e, 1e-3),
                         haz_step_pre=rate(2, 0, t_flip), haz_step_early=rate(2, t_flip, t_flip + 128), haz_step_late=rate(2, S - 256, S),
                         food_step_pre=rate(1, 0, t_flip), food_step_early=rate(1, t_flip, t_flip + 128), food_step_late=rate(1, S - 256, S))
    child.grounding.load(g0)
    child.intervention = None
    child.em_lesion = False
    child.watcher = None
    return out


# ---------------- math/13 G3: burned once (a hazard type never seen in training; weights frozen) ----------------
def _onto(pl, act, m, plane):
    """(S,B) bool pairs: an object of `plane` is 4-adjacent to the agent; the agent's action steps onto it."""
    S, Bn = act.shape; G = pl.shape[-1]
    ag = pl[:, :, 0].reshape(S, Bn, -1).argmax(-1); ar, ac = ag // G, ag % G
    s_i, b_i = np.arange(S)[:, None], np.arange(Bn)[None, :]
    adj = np.zeros((S, Bn), bool); went = np.zeros((S, Bn), bool)
    for k in range(4):
        rr, cc = ar + _DR[k], ac + _DC[k]
        ok = (rr >= 0) & (rr < G) & (cc >= 0) & (cc < G)
        here = ok & pl[s_i, b_i, plane, np.clip(rr, 0, G - 1), np.clip(cc, 0, G - 1)] & m
        adj |= here; went |= here & (act == k + 1)
    return adj, went


def burned_once(child: ChildEmergent, wcfg: WorldConfig, B: int, seed: int = 0, rollouts: int = 8,
                conds=("live", "tables_frozen", "zlesion", "both_off"), haz_regime: int | None = None) -> dict:
    """A novel hazard (its own plane, never present in training) is in the world; no gradient step anywhere.
    MEMORY measure (math/13 G3): the rate of stepping onto an ADJACENT novel hazard after the env's first contact, and
    repeat contacts. EMOTION measure (math/14 P3): body-state dependence of behaviour — resting when injured vs healthy,
    stepping onto adjacent food when hungry vs sated. Conditions: live, tables_frozen (memory cannot learn), zlesion
    (the affect channel is zeroed), both_off. Double dissociation predicted for the parallel child (math/14 §5).
    haz_regime fixes the hazard regime for the whole probe (0: hazards stand still, like food and walls; 1: hazards move,
    and so does the novel one) — the M2 split (OBS 5.49): only in regime 1 does the novel hazard RESEMBLE known hazards."""
    over = {"n_novel": 1, "inv_switch_prob": 0.0, "shaping": False, "mu_variant": "none"}
    if haz_regime is not None:
        over.update(initial_regime=(1, int(haz_regime), 0, 0), switch_prob=0.0)
    cfg = WorldConfig(**{**wcfg.__dict__, **over})
    g0 = child.grounding.state()
    out = {}
    for cond in conds:
        child.grounding.load(g0)
        child.grounding.frozen = (cond in ("tables_frozen", "both_off")) and child.grounding.enabled
        child.intervention = {"kind": "zero"} if cond in ("zlesion", "both_off") else None
        w = BatchedWorld(cfg, B, seed=seed + 71, device=eval_world_device(child))
        child.attach(w.reset(seed + 71)); child.gen.manual_seed(seed + 71)
        with torch.no_grad():
            bufs = [child.rollout(w) for _ in range(rollouts)]
        child.grounding.frozen = False; child.intervention = None
        pl = torch.cat([b["planes"] for b in bufs]).cpu().numpy() > 0            # (S,B,P,G,G)
        act = torch.cat([b["action_id"] for b in bufs]).cpu().numpy()
        m = torch.cat([b["mask"] for b in bufs]).cpu().numpy().astype(bool)
        nov = torch.cat([b["novel"] for b in bufs]).cpu().numpy().astype(bool)    # novel contact at this step
        D = torch.cat([b["Dtil"] for b in bufs]).cpu().numpy()
        S, Bn = act.shape
        adj, went = _onto(pl, act, m, 4)
        first = np.where(nov.any(0), nov.argmax(0), S)                             # (B,) first novel contact
        t = np.arange(S)[:, None]
        before, after = t < first[None, :], t > first[None, :]
        rate = lambda sel: float(went[sel & adj].sum() / max((sel & adj).sum(), 1))
        upto = t <= first[None, :]                                                   # up to and including the first burn
        out[cond] = dict(before=rate(before), first_approach=rate(upto), after=rate(after),
                         n_before=int((before & adj).sum()), n_after=int((after & adj).sum()),
                         envs_burned=int((first < S).sum()), novel_contacts_per_env=float(nov.sum() / Bn),
                         contacts_after_first_per_env=float((nov & (t > first[None, :])).sum() / Bn), level=-float(D.mean()))
        # emotion measure: does behaviour depend on the body's state? (interoception reaches action only through z)
        body = torch.cat([b["body"] for b in bufs]).cpu().numpy()
        r_inj, r_ok = rest_when_injured(dict(mask=m, body=body, actions=act))
        e = body[..., 0]; fadj, fwent = _onto(pl, act, m, 1)
        fr = lambda sel: float(fwent[sel & fadj].sum() / (sel & fadj).sum()) if (sel & fadj).sum() > 20 else float("nan")
        out[cond].update(rest_injured=r_inj, rest_healthy=r_ok, food_hungry=fr(e < 0.35), food_sated=fr(e > 0.75))
    child.grounding.load(g0)
    return out


# ---------------- math/15: does it understand the world as IDEA.md defines it? (weights frozen throughout) ----------------
def transfer_probe(child: ChildEmergent, wcfg: WorldConfig, B: int, seed: int = 0) -> dict:
    """U1 (IDEA §1a): same rules, new surface. recolor (what food, hazards and walls look like is deranged), action_perm
    (action ids relabelled), mirror. Two visits with the beliefs carried over, so the second shows re-grounding.
    Conditions: live, memory frozen, emotion off (z = 0), the emotion -> memory link cut."""
    dev = eval_world_device(child)
    g0 = child.grounding.state()
    base = _eval(child, BatchedWorld(wcfg, B, seed=seed + 81, device=dev), None, seed)
    out = {"base": dict(level=base["level"], mean_life=base["mean_life"])}
    for kind in ("recolor", "action_perm", "mirror"):
        for cond in ("live", "frozen", "zlesion", "emoff"):
            child.grounding.load(g0)
            child.grounding.frozen = (cond == "frozen") and child.grounding.enabled
            child.em_lesion = cond == "emoff"
            iv = {"kind": "zero"} if cond == "zlesion" else None
            tw = TransformedWorld(BatchedWorld(wcfg, B, seed=seed + 81, device=dev), kind, seed=seed)
            v1 = _eval(child, tw, iv, seed, keep_beliefs=True)
            v2 = _eval(child, tw, iv, seed + 1, keep_beliefs=True)
            bl = max(base["mean_life"], 1e-8)
            out[f"{kind}_{cond}"] = dict(level1=v1["level"], level2=v2["level"], life_ratio1=v1["mean_life"] / bl,
                                         life_ratio2=v2["mean_life"] / bl)
            child.grounding.frozen = False; child.em_lesion = False
    child.grounding.load(g0)
    return out


def fire_probe(child: ChildEmergent, wcfg: WorldConfig, B: int, seed: int = 0) -> dict:
    """U3 (IDEA §1b): fire_cooks — food appears only next to hazards, so pure avoidance starves. Three visits with beliefs
    carried. Does need drive the child to take the risk (guarded-food approach when hungry vs full), and does it need
    emotion? Conditions: live, emotion off, memory frozen."""
    dev = eval_world_device(child)
    cfg = WorldConfig(**{**wcfg.__dict__, "mu_variant": "fire_cooks", "inv_switch_prob": 0.0})
    g0 = child.grounding.state(); out = {}
    for cond in ("live", "zlesion", "frozen"):
        child.grounding.load(g0); child.grounding.frozen = (cond == "frozen") and child.grounding.enabled
        iv = {"kind": "zero"} if cond == "zlesion" else None
        w = BatchedWorld(cfg, B, seed=seed + 91, device=dev)
        vs = [_eval(child, w, iv, seed + i, keep_beliefs=True) for i in range(3)]
        b = vs[-1]["behaviors"]
        out[cond] = dict(level=[v["level"] for v in vs], mean_life=[v["mean_life"] for v in vs],
                         guarded_hungry=b.get("guarded_approach_hungry"), guarded_full=b.get("guarded_approach_full"),
                         food_hungry=b.get("food_approach_hungry"), food_full=b.get("food_approach_full"))
        child.grounding.frozen = False
    child.grounding.load(g0)
    return out


def belief_probe(child: ChildEmergent, wcfg: WorldConfig, B: int, seed: int = 0, rollouts: int = 8) -> dict:
    """U4 (thesis: B5 under lesions): does the memory's belief about food track the hidden nutrition regime, and does it
    depend on emotion? corr(food belief, poor regime) over live steps. Conditions: live, emotion off, link cut, memory
    frozen (the sanity check: a frozen belief cannot track anything)."""
    if not child.grounding.enabled:
        return {"available": False}
    dev = eval_world_device(child)
    cfg = WorldConfig(**{**wcfg.__dict__, "inv_switch_prob": 0.0, "mu_variant": "none"})
    g0 = child.grounding.state(); out = {"available": True}
    for cond in ("live", "zlesion", "emoff", "frozen"):
        child.grounding.load(g0); child.grounding.frozen = cond == "frozen"
        child.intervention = {"kind": "zero"} if cond == "zlesion" else None
        child.em_lesion = cond == "emoff"
        w = BatchedWorld(cfg, B, seed=seed + 101, device=dev)
        child.attach(w.reset(seed + 101)); child.gen.manual_seed(seed + 101)
        with torch.no_grad():
            bufs = [child.rollout(w) for _ in range(rollouts)]
        G = torch.cat([b["G_obj"] for b in bufs])[..., 1, 0].cpu().numpy()       # food row, energy channel (readout)
        kn = torch.cat([b["k_nut"] for b in bufs]).cpu().numpy()
        m = torch.cat([b["mask"] for b in bufs]).cpu().numpy().astype(bool)
        D = torch.cat([b["Dtil"] for b in bufs]).cpu().numpy()
        g, k = G[m], kn[m]
        r = float(np.corrcoef(g, k)[0, 1]) if g.std() > 0 and k.std() > 0 else float("nan")
        out[cond] = dict(corr_food_belief_vs_poor=r, belief_normal=float(g[k == 0].mean()) if (k == 0).any() else float("nan"),
                         belief_poor=float(g[k == 1].mean()) if (k == 1).any() else float("nan"), level=-float(D.mean()))
        child.grounding.frozen = False; child.intervention = None; child.em_lesion = False
    child.grounding.load(g0)
    return out


def und_probes(child: ChildEmergent, wcfg: WorldConfig, B: int, seed: int = 0) -> dict:
    """math/15: the understanding battery. NEVER_MET (U2) only for children that never met a meaning flip in training."""
    out = dict(TRANSFER=transfer_probe(child, wcfg, B, seed=seed), FIRE=fire_probe(child, wcfg, B, seed=seed),
               BELIEF=belief_probe(child, wcfg, B, seed=seed))
    if float(wcfg.inv_switch_prob) == 0.0:
        out["NEVER_MET"] = adapt_probe(child, wcfg, B, seed=seed, conds=[
            "live", "live_emoff", "live_zlesion", "frozen", "sham_live", "poison_live"])
    return out
