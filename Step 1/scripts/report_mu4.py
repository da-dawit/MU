"""Verdicts for ADR-E53 stage S2 (math/17 §5): does MU v4's grown emotion emerge, get used, and pay?

  PYTHONPATH=. python scripts/report_mu4.py --life results/box_cw/cw_life5_g0 [--out report.txt]

C   emotion pays: emotion − fixed acts, paired over the same worlds (pushing; picking), and the imagination spent
B   emotion is used: emotion − lesioned emotion (clamped to its mean; shuffled across robots)
M   memory: emotion − memory off; one-shot learning from a drop (memory's own log)
A   emotion emerges (on the life's record, z recomputed with the saved affect system):
      A1 slow (lag-20 autocorrelation of the slow dims against the act scores), A2 valenced (partial correlation with
      future drive beyond current energy and wear), A3 appraisal-triggered (|dz| after a shift, a drop, a wear onset,
      against matched moments), A4 causal (clamping z along its valence direction moves the mental acts)
E   the parent: calls by need (energy) and by age
G   signatures (reported): anticipation of drops
Paired bootstrap intervals over episodes. Missing pieces are skipped and said so.
"""
from __future__ import annotations

import argparse, glob, json, os, pickle, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import cw_mu4 as M4                                        # noqa: E402

PROTOCOLS = [f"P{i}" for i in range(12)]
SPACE_B = ["P2", "P6", "P8", "P9", "P11"]


def boot(d, n=4000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def load_tests(life, task):
    arms = {}
    for f in glob.glob(os.path.join(life, f"test5_{task}*.json")):
        for k, v in json.load(open(f)).items():
            if isinstance(v, dict):
                arms.setdefault(k, {}).update(v)
    return arms


def paired(a, b, protos):
    ps = [p for p in protos if p in a and p in b]
    if not ps:
        return None, []
    d = np.concatenate([np.asarray(a[p]["last"])[:n] - np.asarray(b[p]["last"])[:n]       # paired on the seeds both ran
                        for p in ps for n in [min(len(a[p]["last"]), len(b[p]["last"]))]])
    return boot(d), ps


def recompute_z(aff, segs, dev):
    """z along every life, with the saved affect system (no learning)."""
    out = []
    with torch.no_grad():
        for s in segs:
            h, zs = aff.init_state(1, dev); Z = []
            X = torch.as_tensor(s["x"], device=dev)
            for t in range(len(X)):
                h, zs, z = aff.cell(X[t:t + 1], h, zs); Z.append(z[0])
            out.append(torch.stack(Z).cpu().numpy() if Z else np.zeros((0, 8), np.float32))
    return out


def autocorr(x, lag):
    x = x - x.mean(0)
    if len(x) <= lag:
        return np.nan
    num = (x[lag:] * x[:-lag]).sum(0); den = (x * x).sum(0) + 1e-12
    return float(np.nanmean(num / den))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--life", default="results/box_cw/cw_life5_g0")
    ap.add_argument("--out", default="")
    ap.add_argument("--max_lives", type=int, default=400)
    ap.add_argument("--min_len", type=int, default=80)
    ap.add_argument("--compare", default="", help="another life (generation 0): F, and emotion arm against emotion arm")
    a = ap.parse_args()
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------------------------------------------------------- C, B, M on the protocols
    for task in ("pushing", "picking"):
        T = load_tests(a.life, task)
        if not T:
            say(f"{task}: no test results"); continue
        say(f"== {task}: mean last fractional success and imagination per arm (P0-P11 where run) ==")
        for arm, r in T.items():
            ps = [p for p in PROTOCOLS if p in r]
            say(f"  {arm:10s} n_protocols {len(ps):2d} | mean {np.mean([np.mean(r[p]['last']) for p in ps]):.3f} | "
                f"think {np.mean([r[p]['think'] for p in ps]):.2f} | energy at end {np.mean([r[p]['energy'] for p in ps]):.2f}")
        if "emotion" in T and "fixed" in T:
            c, ps = paired(T["emotion"], T["fixed"], PROTOCOLS)
            cb, _ = paired(T["emotion"], T["fixed"], SPACE_B)
            th_e = np.mean([T["emotion"][p]["think"] for p in ps]); th_f = np.mean([T["fixed"][p]["think"] for p in ps])
            if task == "pushing":
                ok1 = c[1] > 0 and c[0] >= 0.02 and cb is not None and cb[0] >= 0.04 and cb[1] > 0
                ok1p = abs(c[0]) <= 0.01 and th_e <= 0.6 * th_f
                say(f"C1  emotion - fixed: {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] over {len(ps)} protocols; space B "
                    f"{cb[0]:+.3f} [{cb[1]:+.3f}, {cb[2]:+.3f}]  => {'PASS' if ok1 else 'FAIL'}")
                say(f"C1' the same score at <= 60% of the imagination: think {th_e:.2f} vs {th_f:.2f} "
                    f"({th_e / max(th_f, 1e-9):.0%})  => {'PASS' if ok1p else 'FAIL'}")
            else:
                pm = np.mean([np.mean(T["emotion"][p]["last"]) for p in ps])
                say(f"C2  picking with emotion >= 0.15: {pm:.3f}  => {'PASS' if pm >= 0.15 else 'FAIL'}; emotion - "
                    f"fixed {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]")
        if "emotion" in T and "fixed_deep" in T:          # C1d (OBS 5.138): against always thinking deepest
            c, ps = paired(T["emotion"], T["fixed_deep"], PROTOCOLS)
            th_e = np.mean([T["emotion"][p]["think"] for p in ps]); th_d = np.mean([T["fixed_deep"][p]["think"] for p in ps])
            say(f"C1d emotion - fixed at the deepest thinking: {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] over {', '.join(ps)}; "
                f"think {th_e:.2f} vs {th_d:.2f}")
        if "emotion" in T and "rule" in T and paired(T["emotion"], T["rule"], PROTOCOLS)[0] is not None:
            c, ps = paired(T["emotion"], T["rule"], PROTOCOLS)  # R1 (OBS 5.142): against a plain rule, same body signals
            cb, _ = paired(T["emotion"], T["rule"], SPACE_B)
            th_e = np.mean([T["emotion"][p]["think"] for p in ps]); th_r = np.mean([T["rule"][p]["think"] for p in ps])
            en_e = np.mean([T["emotion"][p]["energy"] for p in ps]); en_r = np.mean([T["rule"][p]["energy"] for p in ps])
            dd_e = sum(T["emotion"][p]["deaths"] for p in ps); dd_r = sum(T["rule"][p]["deaths"] for p in ps)
            say(f"R1  emotion - rule: {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] over {len(ps)} protocols"
                + (f"; space B {cb[0]:+.3f} [{cb[1]:+.3f}, {cb[2]:+.3f}]" if cb is not None else "")
                + f"; think {th_e:.2f} vs {th_r:.2f}, end energy {en_e:.2f} vs {en_r:.2f}, deaths {dd_e} vs {dd_r}"
                + f"  => {'emotion ahead' if c[1] > 0 else 'rule ahead' if c[2] < 0 else 'no difference shown'}")
        for les in ("z_mean", "z_shuffle", "memory_off", "link_off"):
            if "emotion" in T and les in T:
                c, ps = paired(T["emotion"], T[les], PROTOCOLS)
                tag = {"z_mean": "B1", "z_shuffle": "B1", "memory_off": "M3", "link_off": "M4"}[les]
                say(f"{tag}  emotion - {les}: {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] over {', '.join(ps)}  => "
                    f"{'used (CI > 0)' if c[1] > 0 else 'not shown'}")
        say()

    # ---------------------------------------------------------------- the life's history
    hf = os.path.join(a.life, "history.json")
    if os.path.exists(hf):
        say("== the life ==")
        for h in json.load(open(hf)):
            if "round" in h:
                say(f"  life {h['round']} {h['task']:8s} fs {h['F_last']:.3f} energy {h['energy']:.2f} wear {h['wear']:.3f} "
                    f"deaths {h['deaths']} think {h['think']:.2f} calls {h['calls']} care {h['care']} memory "
                    f"{h.get('mem_kinds')} kinds / {h.get('mem_events')} touches")
            elif "track_last" in h:
                say(f"  [{h['stage']}] {h['task']:8s} tracking {h['track_last']:.3f} think {h['think']:.2f}")
        say()

    # ---------------------------------------------------------------- F and D: against another life (S3)
    if a.compare and os.path.exists(os.path.join(a.compare, "history.json")):
        say(f"== against {a.compare} ==")
        H = json.load(open(hf)) if os.path.exists(hf) else []
        H0 = json.load(open(os.path.join(a.compare, "history.json")))
        n_rounds = max([h["round"] for h in H if "round" in h] or [6])
        for task in ("pushing", "picking"):
            ref = [h["track_last"] for h in H0 if h.get("task") == task and h.get("stage") == "consolidated"]
            mine = [(h["stage"], h["track_last"]) for h in H if h.get("task") == task and "track_last" in h]
            if not ref or not mine:
                continue
            reach = next((st for st, v in mine if st.startswith("life ") and v >= ref[0]), None)
            frac = int(reach.split()[1]) / n_rounds if reach else None
            say(f"F   {task}: tracking " + ", ".join(f"{st} {v:.3f}" for st, v in mine) + f" | the other's final "
                f"{ref[0]:.3f} | reached at {reach or 'never'}" + (f" ({frac:.0%} of the practice)" if frac else "") +
                f"  => {'PASS' if frac is not None and frac <= 0.75 else 'FAIL'} (needs <= 75%)")
        for task in ("pushing", "picking"):
            T, T0 = load_tests(a.life, task), load_tests(a.compare, task)
            if "emotion" in T and "emotion" in T0:
                c, ps = paired(T["emotion"], T0["emotion"], PROTOCOLS)
                cb, _ = paired(T["emotion"], T0["emotion"], SPACE_B)
                say(f"    {task}: this life's emotion - the other's: {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] over "
                    f"{len(ps)} protocols" + (f"; space B {cb[0]:+.3f} [{cb[1]:+.3f}, {cb[2]:+.3f}]" if cb else ""))
        say()

    # ---------------------------------------------------------------- A, E, G on the record of the lives
    lf, mf = os.path.join(a.life, "lives.npz"), os.path.join(a.life, "mind4.pt")
    if not (os.path.exists(lf) and os.path.exists(mf)):
        say("no lives.npz / mind4.pt: emergence tests skipped")
    else:
        D = np.load(lf); n = len(D["dead"]); rng = np.random.default_rng(0)
        idx = rng.permutation(n)[:a.max_lives]
        segs = [dict(x=D[f"x_{i}"], a=D[f"a_{i}"], D=D[f"D_{i}"], wi=D[f"wi_{i}"], dec=D[f"dec_{i}"],
                     ev=D[f"ev_{i}"] if f"ev_{i}" in D else np.zeros(len(D[f"D_{i}"]), np.int64)) for i in idx]
        segs = [s for s in segs if len(s["D"]) > a.min_len]
        ck = torch.load(mf, map_location=dev)
        aff = M4.load_affect(ck, dev)
        ctx = lambda x: (torch.as_tensor(np.asarray(x)[:, M4.X_PRESENT:M4.X_PRESENT + 1], device=dev, dtype=torch.float32)
                         if aff.nc and np.asarray(x).shape[1] == M4.NX else None)   # the heads' context (OBS 5.142)
        Z = recompute_z(aff, segs, dev)
        say(f"== emergence (A), {len(segs)} lives recomputed ==")
        # A1 slow
        ac_z = np.nanmean([autocorr(z[:, 2:], 20) for z in Z])
        with torch.no_grad():
            sc = [torch.cat([g[..., 1].mean(0) for g in aff.contrib(torch.as_tensor(z, device=dev), ctx(s["x"]))[1]],
                            -1).cpu().numpy() for s, z in zip(segs, Z)]
        ac_l = np.nanmean([autocorr(s, 20) for s in sc])
        say(f"A1  lag-20 autocorrelation: slow z {ac_z:.2f}, act scores {ac_l:.2f}  => "
            f"{'PASS' if ac_z >= 0.5 and ac_z - ac_l >= 0.2 else 'FAIL'}")
        # A2 valence: z -> mean future drive over 50 steps, residualized on current energy and wear
        Xs, Ys, Cs = [], [], []
        for s, z in zip(segs, Z):
            T_ = len(s["D"]) - 50
            if T_ <= 0:
                continue
            fut = np.array([s["D"][t + 1:t + 51].mean() for t in range(T_)])
            Xs.append(z[:T_]); Ys.append(fut); Cs.append(s["x"][:T_, 0:4])
        half = len(Xs) // 2
        if half >= 2:
            def resid(y, C):
                C1 = np.c_[C, np.ones(len(C))]; beta = np.linalg.lstsq(C1, y, rcond=None)[0]; return y - C1 @ beta
            Xf, Yf, Cf = (np.concatenate(v[:half]) for v in (Xs, Ys, Cs))
            Xe, Ye, Ce = (np.concatenate(v[half:]) for v in (Xs, Ys, Cs))
            v = np.linalg.lstsq(np.c_[resid(Xf, Cf), np.ones(len(Xf))], resid(Yf, Cf), rcond=None)[0][:-1]
            r = np.corrcoef(resid(Xe, Ce) @ v, resid(Ye, Ce))[0, 1]
            say(f"A2  partial correlation of z . v with future drive (beyond current energy and wear): {r:+.2f}  => "
                f"{'PASS' if abs(r) >= 0.3 else 'FAIL'}")
        else:
            v = None; say("A2  too few lives")
        # A3 appraisal-triggered change
        def dz_after(mask_fn):
            ev_d, base_d = [], []
            for s, z in zip(segs, Z):
                dz = np.r_[0, np.linalg.norm(np.diff(z, axis=0), axis=1)]
                m = mask_fn(s)
                for t in np.nonzero(m)[0]:
                    if t + 10 < len(dz):
                        ev_d.append(dz[t + 1:t + 11].mean())
                        u = rng.integers(0, max(1, len(dz) - 11))
                        if not m[max(0, u - 10):u + 11].any():
                            base_d.append(dz[u + 1:u + 11].mean())
            if len(ev_d) < 5 or len(base_d) < 5:
                return None, len(ev_d)
            pooled = np.sqrt((np.var(ev_d) + np.var(base_d)) / 2) + 1e-12
            return (np.mean(ev_d) - np.mean(base_d)) / pooled, len(ev_d)
        ds = {"shift": dz_after(lambda s: (s["ev"] & 1) > 0), "drop": dz_after(lambda s: (s["ev"] & 2) > 0),
              "wear onset": dz_after(lambda s: s["wi"] > 0.005)}
        felt = dz_after(lambda s: (s["ev"] & 8) > 0)            # A3' (secondary, OBS 5.129): a shift dated when first felt
        if felt[1]:
            say(f"A3' a shift dated at the first touch after it: Cohen's d "
                f"{('%.2f' % felt[0]) if felt[0] is not None else 'n/a'} (n {felt[1]})")
        big = sum(1 for d_, _ in ds.values() if d_ is not None and d_ >= 0.8)
        say("A3  Cohen's d of |dz| after events: " + ", ".join(f"{k} {('%.2f' % d_) if d_ is not None else 'n/a'} (n {n_})"
                                                           for k, (d_, n_) in ds.items())
            + f"  => {'PASS' if big >= 2 else 'FAIL'}")
        # A4 causal clamp along v
        if v is not None:
            zd = np.concatenate([z[s["dec"] > 0] for s, z in zip(segs, Z)])
            xdec = np.concatenate([s["x"][s["dec"] > 0] for s in segs]); cd = ctx(xdec)
            if len(zd) > 20:
                vh = v / (np.linalg.norm(v) + 1e-12); proj = zd @ vh; sd = proj.std()
                rates = {}
                for sgn in (+2, -2):
                    zc = zd + np.outer(sgn * sd - (proj - proj.mean()), vh)
                    acts = M4.choose_acts(aff, torch.as_tensor(zc, device=dev, dtype=torch.float32),
                                          age=np.full(len(zc), 1e6), rng=np.random.default_rng(0), eps0=0, eps1=0, c=cd,
                                          e=xdec[:, 0])
                    rates[sgn] = dict(think_high=(acts[:, 0] == 2).mean(), cautious=(acts[:, 1] == 2).mean(),
                                      hold=(acts[:, 3] == 1).mean(), call=(acts[:, 4] == 1).mean())
                moved = [k for k in rates[2] if abs(rates[2][k] - rates[-2][k]) >= 0.3 * max(rates[2][k], rates[-2][k], 1e-9)
                         and max(rates[2][k], rates[-2][k]) > 0.02]
                say("A4  acts at +2 / -2 SD along the valence direction: " + ", ".join(
                    f"{k} {rates[2][k]:.2f}/{rates[-2][k]:.2f}" for k in rates[2]) + f"  => "
                    f"{'PASS' if len(moved) >= 2 else 'FAIL'} ({', '.join(moved) or 'none moved'})")
        # G4 metacognition (OBS 5.126): does MU think harder where its plan is still settling?
        if segs and segs[0]["x"].shape[1] == M4.NX:
            un_ = np.concatenate([s["x"][s["dec"] > 0, M4.X_UNSETTLED] for s in segs])
            tk_ = np.concatenate([s["a"][s["dec"] > 0, 0] for s in segs])
            if len(un_) > 40 and un_.std() > 0:
                lo_, hi_ = np.quantile(un_, [0.25, 0.75])
                th = np.asarray([M4.THINK[k][0] * M4.THINK[k][1] for k in range(len(M4.THINK))], float)
                th = th / th[1]                                                  # thinking relative to the default
                t_hi, t_lo = th[tk_[un_ >= hi_]].mean(), th[tk_[un_ <= lo_]].mean()
                say(f"G4  thinking where the plan is unsettled (top quarter) {t_hi:.2f} vs settled (bottom quarter) "
                    f"{t_lo:.2f}  => {'thinks where it pays' if t_hi > 1.2 * t_lo else 'not shown'}")
        # G5 (OBS 5.129): does MU hold when it is gripping? (decisions; its own acts, not exploration-free)
        cube_f = np.concatenate([s["x"][s["dec"] > 0, 7:10] for s in segs]) * 2.0      # x holds force / 2
        hold_ = np.concatenate([s["a"][s["dec"] > 0, 3] for s in segs])
        grip_ = (cube_f > 0.2).sum(1) >= 2
        if grip_.any() and (~grip_).any():
            say(f"G5  hold chosen while gripping {hold_[grip_].mean():.2f} vs not gripping {hold_[~grip_].mean():.2f}")
        # E0', E1' (secondary, OBS 5.129): the call MU's emotion itself prefers, without exploration, by need and
        # presence; and the call's learned worth (forecast drive 50 steps on, call minus silent; < 0 = calling helps)
        if segs and segs[0]["x"].shape[1] == M4.NX:
            zd = np.concatenate([z[s["dec"] > 0] for s, z in zip(segs, Z)])
            xd = np.concatenate([s["x"][s["dec"] > 0] for s in segs])
            if len(zd) > 40:
                zt = torch.as_tensor(zd, device=dev, dtype=torch.float32)
                det_all = M4.choose_acts(aff, zt, age=xd[:, -1] * M4.LIFE, rng=np.random.default_rng(0), beta0=0.0,
                                         eps0=0.0, eps1=0.0, c=ctx(xd), e=xd[:, 0])
                det, det_t = det_all[:, 4], det_all[:, 0]
                with torch.no_grad():
                    _, gj = aff.contrib(zt, ctx(xd))
                    gs = gj[4][..., M4.HORIZONS.index(50)].mean(0).cpu().numpy()       # (n, 2): silent, call
                worth = gs[:, 1] - gs[:, 0]
                en, pr = xd[:, 0], xd[:, -2] > 0.5
                cells = {"needy, someone there": (en < 0.3) & pr, "sated, someone there": (en > 0.6) & pr,
                         "needy, alone": (en < 0.3) & ~pr, "sated, alone": (en > 0.6) & ~pr}
                with torch.no_grad():                    # G6 (OBS 5.133): what thinking is worth, as emotion believes
                    gt = gj[0].mean(0).cpu().numpy()                                  # (n, 3 tiers, NT)
                hz = [M4.HORIZONS.index(h_) for h_ in (50, 250)]
                un = xd[:, M4.X_UNSETTLED]; un_hi = un >= np.quantile(un, 0.75); un_lo = un <= np.quantile(un, 0.25)
                say("G6  thinking's learned worth (forecast drive at 50 / 250 steps, deep or light minus the default; "
                    "< 0 = it helps):")
                for name, mk in {"plan unsettled": un_hi, "plan settled": un_lo, "needy": en < 0.3, "sated": en > 0.6}.items():
                    if mk.sum() > 10:
                        d_deep = [float((gt[mk, 2, h_] - gt[mk, 1, h_]).mean()) for h_ in hz]
                        d_light = [float((gt[mk, 0, h_] - gt[mk, 1, h_]).mean()) for h_ in hz]
                        say(f"      {name:15s} n {int(mk.sum()):6d} | deep {d_deep[0]:+.4f} / {d_deep[1]:+.4f} | light "
                            f"{d_light[0]:+.4f} / {d_light[1]:+.4f} | chooses deep {(det_t[mk] == 2).mean():.2f}, light "
                            f"{(det_t[mk] == 0).mean():.2f}")
                say("E'  the call emotion prefers (no exploration) and its learned worth (drive 50 on, call - silent):")
                for name, mk in cells.items():
                    if mk.sum() > 10:
                        say(f"      {name:22s} n {int(mk.sum()):6d} | calls {det[mk].mean():.2f} | worth {worth[mk].mean():+.4f}")
        # E the parent: calls by need and by age (decision moments)
        e_, call_, age_, pr_ = [], [], [], []
        for s in segs:
            d = s["dec"] > 0
            e_.append(s["x"][d, 0]); call_.append(s["a"][d, 4]); age_.append(s["x"][d, -1] * M4.LIFE)
            pr_.append(s["x"][d, -2] if s["x"].shape[1] == M4.NX else np.ones(int(d.sum())))   # someone there
        e_, call_, age_, pr_ = (np.concatenate(v_) if len(v_) else np.zeros(0) for v_ in (e_, call_, age_, pr_))
        if (pr_ < 0.5).any() and (pr_ > 0.5).any():
            say(f"E0  call rate with someone there {call_[pr_ > 0.5].mean():.3f} vs alone {call_[pr_ < 0.5].mean():.3f}"
                f"  => {'calls follow an answerer' if call_[pr_ > 0.5].mean() > 2 * call_[pr_ < 0.5].mean() else 'not shown'}")
        keep = pr_ > 0.5                                                         # E1, E2: where someone can answer
        e_, call_, age_ = e_[keep], call_[keep], age_[keep]
        if len(e_):
            needy, sated = call_[e_ < 0.3].mean() if (e_ < 0.3).any() else np.nan, call_[e_ > 0.6].mean() if (e_ > 0.6).any() else np.nan
            say(f"E1  call rate when needy (energy < 0.3) {needy:.3f} vs sated (> 0.6) {sated:.3f}: ratio "
                f"{needy / max(sated, 1e-9):.1f}  => {'PASS' if needy >= 3 * sated else 'FAIL'}")
            q = np.quantile(age_, [0.25, 0.75]) if len(age_) > 10 else (0, 0)
            young, old = call_[age_ <= q[0]].mean(), call_[age_ >= q[1]].mean()
            say(f"E2  call rate young (age <= {q[0]:.0f}) {young:.3f} vs old (>= {q[1]:.0f}) {old:.3f}  => "
                f"{'PASS' if young > old else 'FAIL'}")
    # ---------------------------------------------------------------- memory's own log
    pf = os.path.join(a.life, "memory_caregiver.pkl")
    if os.path.exists(pf):
        mc = pickle.load(open(pf, "rb")); mem = mc["memory"]
        say(f"== memory: {len(mem.protos)} kinds, {mem.events} touches ==")
        after = {}
        for i, (k, g, dropped, held, om) in enumerate(mem.log):
            if dropped:
                nxt = next(((g2, d2) for (k2, g2, d2, h2, o2) in mem.log[i + 1:] if k2 == k), None)
                prv = next(((g0, d0) for (k0, g0, d0, h0, o0) in reversed(mem.log[:i]) if k0 == k), None)
                if nxt and prv:
                    after.setdefault("dg", []).append(nxt[0] - prv[0]); after.setdefault("next_drop", []).append(nxt[1])
        if after:
            say(f"M1  after a drop, the next grip on that kind: {np.mean(after['dg']) * 1000:+.2f} mm; next touch dropped "
                f"{np.mean(after['next_drop']):.2f} (n {len(after['dg'])})")
        if mc.get("caregiver") is not None:
            cg = mc["caregiver"]
            tables = getattr(cg, "tables", {None: dict(sum=cg.sum, cnt=cg.cnt)})
            for ctx, tb in tables.items():
                if (tb["cnt"] > 1).any():
                    say(f"the parent's learned relief in {ctx or 'its scene'} by care (rows none/feed/soothe/guide) x "
                        f"age band:\n" + np.array2string(np.where(tb["cnt"] > 1, tb["sum"] / tb["cnt"], np.nan), precision=3))
    if a.out:
        open(a.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
