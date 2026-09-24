"""Emergence criteria C1–C4 (IDEA §7) computed offline from saved traces.
C5 (clamp/lesion) needs interventions at evaluation time and lives in the child (Step 2).

Traces: dict of arrays with a leading step axis S and env axis B:
  z (S,B,4) u (S,B,4) body (S,B,31) Dtil (S,B) k_food,k_haz (S,B) contact,ate,rebirth,terminal,mask (S,B)
  bm_err (S,B) logits (S,B,5) actions (S,B)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _life_id(rebirth: np.ndarray) -> np.ndarray:
    """(S,B) integer life index per env; increments at each rebirth step."""
    return np.cumsum(rebirth.astype(np.int64), axis=0)


def _valid_pairs(mask, life, k):
    """pairs (t, t+k) inside one life and both live."""
    S = mask.shape[0]
    return mask[:S - k] & mask[k:] & (life[:S - k] == life[k:])


def lag_autocorr(x: np.ndarray, mask: np.ndarray, life: np.ndarray, k: int) -> float:
    """x (S,B,D). Mean over dims of the pooled lag-k autocorrelation over valid pairs."""
    S = x.shape[0]
    vp = _valid_pairs(mask, life, k)
    if vp.sum() < 100:
        return float("nan")
    a = x[:S - k][vp]; b = x[k:][vp]                      # (N,D)
    a = a - a.mean(0); b = b - b.mean(0)
    num = (a * b).mean(0); den = np.sqrt((a ** 2).mean(0) * (b ** 2).mean(0)) + 1e-12
    return float(np.mean(num / den))


def c1_slow(tr: dict, lag: int = 20, rho_u_min: float = 0.5, margin: float = 0.2) -> dict:
    life = _life_id(tr["rebirth"])
    mask = tr["mask"].astype(bool)
    rho_u = lag_autocorr(tr["u"], mask, life, lag)
    rho_z = lag_autocorr(tr["z"], mask, life, lag)
    rho_logit = lag_autocorr(tr["logits"] - tr["logits"].mean(-1, keepdims=True), mask, life, lag)
    return dict(rho_u=rho_u, rho_z=rho_z, rho_logits=rho_logit, lag=lag,
                passed=bool(rho_u >= rho_u_min and (rho_u - rho_logit) >= margin))


def _fit_probe(X: np.ndarray, y: np.ndarray, Xte: np.ndarray, yte: np.ndarray, epochs: int = 300, seed: int = 0) -> float:
    """L2-regularized multinomial logistic regression (lbfgs); returns held-out mean log-likelihood."""
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd; Xtes = (Xte - mu) / sd
    clf = LogisticRegression(C=0.05, max_iter=300, tol=1e-4)
    clf.fit(Xs, y)
    P = clf.predict_proba(Xtes)
    cls = list(clf.classes_)
    idx = np.array([cls.index(v) if v in cls else -1 for v in yte])
    ll = np.log(np.clip(P[np.arange(len(yte)), np.maximum(idx, 0)], 1e-9, 1.0))
    ll[idx < 0] = np.log(1e-9)
    return float(ll.mean())


def _planes_flat(tr: dict) -> np.ndarray:
    """(S,B,5*G*G) float32 from packed bits, or None if traces have no planes."""
    if "planes_packed" not in tr:
        return None
    S, B, _ = tr["planes_packed"].shape
    n = int(np.prod(tr["planes_dim"]))
    return np.unpackbits(tr["planes_packed"], axis=-1)[..., :n].astype(np.float32)


def c2_global_modulation(tr: dict, min_nats: float = 0.05, max_n: int = 40000, seed: int = 0) -> dict:
    """Held-out log-likelihood gain of an action probe using (planes, body, z) over (planes, body):
    does z add anything beyond the CURRENT observation, i.e. history or appraisal."""
    mask = tr["mask"].astype(bool)
    S, B = mask.shape
    rng = np.random.default_rng(seed)
    envs = rng.permutation(B); tr_e, te_e = envs[: B // 2], envs[B // 2:]
    planes = _planes_flat(tr)
    def build(es):
        m = mask[:, es]
        o = tr["body"][:, es][m]                                  # (N,31)
        if planes is not None:
            o = np.concatenate([planes[:, es][m], o], 1)         # (N,500+31)
        z = tr["z"][:, es][m]; a = tr["actions"][:, es][m]
        if len(a) > max_n:
            sel = rng.choice(len(a), max_n, replace=False); o, z, a = o[sel], z[sel], a[sel]
        return o, z, a
    o_tr, z_tr, a_tr = build(tr_e); o_te, z_te, a_te = build(te_e)
    ll_o = _fit_probe(o_tr, a_tr, o_te, a_te, seed=seed)
    ll_oz = _fit_probe(np.concatenate([o_tr, z_tr], 1), a_tr, np.concatenate([o_te, z_te], 1), a_te, seed=seed)
    gain = ll_oz - ll_o
    return dict(ll_body=ll_o, ll_body_z=ll_oz, gain_nats=gain, passed=bool(gain >= min_nats))


def future_energy(tr: dict, window: int = 100) -> np.ndarray:
    """(S,B) mean energy over the next `window` steps within the same life (nan if fewer than 10)."""
    e = tr["body"][..., 0]; mask = tr["mask"].astype(bool); life = _life_id(tr["rebirth"])
    S, B = e.shape
    out = np.full((S, B), np.nan)
    ce = np.cumsum(np.where(mask, e, 0.0), axis=0); cn = np.cumsum(mask.astype(np.int64), axis=0)
    for t in range(S - 10):
        t2 = min(S - 1, t + window)
        same = life[t2] == life[t]
        # truncate the window at the end of the life: find last index in life
        n = cn[t2] - cn[t]; s = ce[t2] - ce[t]
        ok = mask[t] & same & (n >= 10)
        out[t][ok] = (s / np.maximum(n, 1))[ok]
    return out


def _residualize(Y: np.ndarray, C: np.ndarray, C_fit: np.ndarray, Y_fit: np.ndarray) -> np.ndarray:
    """Remove from Y what a linear function of the controls C explains (fit on the fit split)."""
    A = np.concatenate([C_fit, np.ones((len(C_fit), 1))], 1)
    W, *_ = np.linalg.lstsq(A, Y_fit, rcond=None)
    return Y - np.concatenate([C, np.ones((len(C), 1))], 1) @ W


def c3_valence(tr: dict, window: int = 100, min_abs_corr: float = 0.3, seed: int = 0) -> dict:
    """Partial correlation: z reads the body directly, so both z and future energy are
    residualized on the current 13 body sensors before the direction is fit. Otherwise the
    correlation is inherited from current energy and says nothing about z."""
    fe = future_energy(tr, window)
    mask = tr["mask"].astype(bool) & ~np.isnan(fe)
    S, B = mask.shape
    rng = np.random.default_rng(seed)
    envs = rng.permutation(B); fit_e, ev_e = envs[: B // 2], envs[B // 2:]
    Zf = tr["z"][:, fit_e][mask[:, fit_e]]; yf = fe[:, fit_e][mask[:, fit_e]]; Cf = tr["body"][:, fit_e][mask[:, fit_e]][:, :13]
    Ze = tr["z"][:, ev_e][mask[:, ev_e]]; ye = fe[:, ev_e][mask[:, ev_e]]; Ce = tr["body"][:, ev_e][mask[:, ev_e]][:, :13]
    if len(yf) < 100 or len(ye) < 100:
        return dict(abs_corr=float("nan"), passed=False)
    raw_corr = float(np.corrcoef(Ze[:, 0], ye)[0, 1])
    Zf_r = _residualize(Zf, Cf, Cf, Zf); yf_r = _residualize(yf, Cf, Cf, yf)
    Ze_r = _residualize(Ze, Ce, Cf, Zf); ye_r = _residualize(ye, Ce, Cf, yf)
    A = np.concatenate([Zf_r, np.ones((len(Zf_r), 1))], 1)
    v, *_ = np.linalg.lstsq(A, yf_r, rcond=None)
    pred = np.concatenate([Ze_r, np.ones((len(Ze_r), 1))], 1) @ v
    corr = float(np.corrcoef(pred, ye_r)[0, 1])
    per_dim = [float(np.corrcoef(Ze_r[:, i], ye_r)[0, 1]) for i in range(Ze_r.shape[1])]
    return dict(abs_partial_corr=abs(corr), direction=v[:-1].tolist(), per_dim_partial_corr=per_dim,
                raw_corr_dim0=raw_corr, n_eval=int(len(ye)), passed=bool(abs(corr) >= min_abs_corr))


def _event_triggered(dz: np.ndarray, events: np.ndarray, mask: np.ndarray, life: np.ndarray, post: int, rng) -> tuple:
    """mean ||dz|| in (t, t+post] after event steps vs matched random non-event steps."""
    S, B = events.shape
    ev_idx = np.argwhere(events[: S - post] & mask[: S - post])
    if len(ev_idx) < 20:
        return float("nan"), float("nan"), 0
    def resp(idx):
        vals = []
        for t, b in idx:
            seg = slice(t + 1, t + 1 + post)
            ok = mask[seg, b] & (life[seg, b] == life[t, b])
            if ok.sum() >= post // 2:
                vals.append(dz[seg, b][ok].mean())
        return np.array(vals)
    r_ev = resp(ev_idx)
    non = np.argwhere(~events[: S - post] & mask[: S - post])
    non = non[rng.choice(len(non), size=min(len(non), 5 * len(ev_idx)), replace=False)]
    r_non = resp(non)
    if len(r_ev) < 10 or len(r_non) < 10:
        return float("nan"), float("nan"), int(len(r_ev))
    pooled = np.sqrt((r_ev.var() + r_non.var()) / 2) + 1e-12
    return float((r_ev.mean() - r_non.mean()) / pooled), float(r_ev.mean() / (r_non.mean() + 1e-12)), int(len(r_ev))


def c4_appraisal(tr: dict, post: int = 10, min_d: float = 0.8, min_types: int = 2, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    mask = tr["mask"].astype(bool); life = _life_id(tr["rebirth"])
    z = tr["z"]; dz = np.zeros(z.shape[:2]); dz[1:] = np.linalg.norm(z[1:] - z[:-1], axis=-1)
    if "latent" in tr:                                           # latent switches only (invisible on screen)
        switch = tr["latent"].astype(bool)
    else:
        switch = np.zeros_like(mask); switch[1:] = (tr["k_food"][1:] != tr["k_food"][:-1]) | (tr["k_haz"][1:] != tr["k_haz"][:-1])
    contact = tr["contact"].astype(bool)
    thr = np.quantile(tr["bm_err"][mask], 0.95)
    spike = (tr["bm_err"] >= thr) & mask
    out = {}
    n_pass = 0
    for name, ev in (("regime_switch", switch), ("hazard_contact", contact), ("body_model_error_spike", spike)):
        d, ratio, n = _event_triggered(dz, ev, mask, life, post, rng)
        out[name] = dict(cohens_d=d, ratio=ratio, n_events=n)
        n_pass += int(not np.isnan(d) and d >= min_d)
    out["passed"] = bool(n_pass >= min_types); out["n_types_passed"] = n_pass
    return out


def b2_adaptation(tr: dict, win: int = 100) -> dict:
    """Level (−D) in the windows before / just after / later after a latent switch, within the same life."""
    if "latent" not in tr:
        return dict(n=0)
    mask = tr["mask"].astype(bool); life = _life_id(tr["rebirth"]); D = tr["Dtil"]
    S, B = mask.shape
    ev = np.argwhere(tr["latent"].astype(bool) & mask)
    pre, post1, post2 = [], [], []
    for t, b in ev:
        if t < win or t + 2 * win >= S:
            continue
        ok_pre = mask[t - win:t, b] & (life[t - win:t, b] == life[t, b])
        ok_p1 = mask[t:t + win, b] & (life[t:t + win, b] == life[t, b])
        ok_p2 = mask[t + win:t + 2 * win, b] & (life[t + win:t + 2 * win, b] == life[t, b])
        if ok_pre.sum() > win // 2 and ok_p1.sum() > win // 2 and ok_p2.sum() > win // 2:
            pre.append(-D[t - win:t, b][ok_pre].mean()); post1.append(-D[t:t + win, b][ok_p1].mean()); post2.append(-D[t + win:t + 2 * win, b][ok_p2].mean())
    if len(pre) < 10:
        return dict(n=len(pre))
    pre, post1, post2 = map(np.array, (pre, post1, post2))
    # behavioral adaptation: P(move) before vs after a switch INTO poor nutrition / INTO high fragility
    a = tr["actions"]; out_b = {}
    for key, name in (("k_nut", "into_poor_nutrition"), ("k_frag", "into_high_fragility")):
        if key not in tr:
            continue
        into = np.zeros_like(mask); into[1:] = (tr[key][1:] == 1) & (tr[key][:-1] == 0)
        ev2 = np.argwhere(into & mask); mv_pre, mv_post = [], []
        for t, b in ev2:
            if t < win or t + win >= S:
                continue
            ok_pre = mask[t - win:t, b] & (life[t - win:t, b] == life[t, b]); ok_p = mask[t:t + win, b] & (life[t:t + win, b] == life[t, b])
            if ok_pre.sum() > win // 2 and ok_p.sum() > win // 2:
                mv_pre.append((a[t - win:t, b][ok_pre] > 0).mean()); mv_post.append((a[t:t + win, b][ok_p] > 0).mean())
        if len(mv_pre) >= 10:
            out_b[name] = dict(n=len(mv_pre), move_pre=float(np.mean(mv_pre)), move_post=float(np.mean(mv_post)),
                               move_change=float(np.mean(mv_post) - np.mean(mv_pre)))
    return dict(n=int(len(pre)), level_pre=float(pre.mean()), level_post1=float(post1.mean()), level_post2=float(post2.mean()),
                drop=float((pre - post1).mean()), recovery=float((post2 - post1).mean()), behavior=out_b)


def b5_belief(tr: dict) -> dict:
    """Does the agent's body-grounded knowledge track the invisible regimes?
    G_obj[food].delta_e should be lower when nutrition is poor; G_obj[hazard].delta_d higher when fragile."""
    if "G_obj" not in tr:
        return dict(available=False)
    m = tr["mask"].astype(bool)
    G = tr["G_obj"]                                  # (S,B,P,K): planes agent,food,hazard,wall,novel; K: de,dd,skin,blocked
    food_de = G[..., 1, 0][m]; haz_dd = G[..., 2, 1][m]
    out = dict(available=True, food_value_mean=float(food_de.mean()), hazard_harm_mean=float(haz_dd.mean()),
               wall_blocked_mean=float(G[..., 3, 3][m].mean()))
    if "k_nut" in tr:
        kn = tr["k_nut"][m]; kf = tr["k_frag"][m]
        out["food_value_normal"] = float(food_de[kn == 0].mean()) if (kn == 0).sum() > 100 else float("nan")
        out["food_value_poor"] = float(food_de[kn == 1].mean()) if (kn == 1).sum() > 100 else float("nan")
        out["hazard_harm_normal"] = float(haz_dd[kf == 0].mean()) if (kf == 0).sum() > 100 else float("nan")
        out["hazard_harm_fragile"] = float(haz_dd[kf == 1].mean()) if (kf == 1).sum() > 100 else float("nan")
        out["corr_food_value_vs_poor"] = float(np.corrcoef(food_de, kn)[0, 1]) if kn.std() > 0 else float("nan")
        out["corr_hazard_harm_vs_fragile"] = float(np.corrcoef(haz_dd, kf)[0, 1]) if kf.std() > 0 else float("nan")
        out["passed"] = bool(out["corr_food_value_vs_poor"] < -0.3 or out["corr_hazard_harm_vs_fragile"] > 0.3)
    return out


def run_all(tr: dict, crit_cfg: dict) -> dict:
    c1 = c1_slow(tr, crit_cfg["C1"]["lag"], crit_cfg["C1"]["rho_u_min"], crit_cfg["C1"]["margin_over_logits"])
    c2 = c2_global_modulation(tr, crit_cfg["C2"]["min_nats_per_step"])
    c3 = c3_valence(tr, crit_cfg["C3"]["future_window"], crit_cfg["C3"]["min_abs_corr"])
    c4 = c4_appraisal(tr, crit_cfg["C4"]["post_event_steps"], crit_cfg["C4"]["min_cohens_d"], crit_cfg["C4"]["min_event_types"])
    return dict(C1=c1, C2=c2, C3=c3, C4=c4, B2=b2_adaptation(tr), B5=b5_belief(tr), n_steps=int(tr["mask"].sum()))
