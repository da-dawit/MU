"""Verdicts for ADR-E42 co-regulation (math/10 §4) + the corrected adaptation probe (poison).

E1 honest distress: cry(needy) - cry(sated) and tend(cry) - tend(silent), late in each life, in the dyad
E2 need in the affect: held-out R^2 of energy deficit and damage from z (deployed traces)
E3 valence as a correlate: max |corr| of a z dimension with -d/dt body-model error and with d/dt policy
   confidence, vs a time-shuffled baseline (nothing trains z toward either)
E4 internalisation: deployed ALONE vs care_none and plain_ppo
X1' poison: food turns poisonous mid-life, weights frozen: deficit after adapting and the fall in food-stepping
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from report_e38 import load, lv, d   # noqa: E402


def _late(logs, key, frac=0.3):
    v = []
    for gl in logs:
        n = len(gl); tail = gl[int(n * (1 - frac)):]
        v += [e[key] for e in tail if key in e and e[key] == e[key]]
    return float(np.mean(v)) if v else float("nan")


def _early(logs, key, frac=0.3):
    v = []
    for gl in logs:
        head = gl[:max(1, int(len(gl) * frac))]
        v += [e[key] for e in head if key in e and e[key] == e[key]]
    return float(np.mean(v)) if v else float("nan")


def ridge_r2(X, y, lam=1e-2):
    n = len(y); idx = np.random.default_rng(0).permutation(n); tr, te = idx[: n // 2], idx[n // 2:]
    A = np.c_[X[tr], np.ones(len(tr))]
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y[tr])
    p = np.c_[X[te], np.ones(len(te))] @ w
    return float(1 - ((y[te] - p) ** 2).sum() / max(((y[te] - y[te].mean()) ** 2).sum(), 1e-12))


def affect_readouts(root, arm):
    out = {"need_r2": [], "dmg_r2": [], "val_err": [], "val_conf": [], "val_err_null": [], "val_conf_null": []}
    for f in sorted((Path(root) / arm).glob("*_traces.npz")):
        t = np.load(f); m = t["mask"].astype(bool); z = t["z"]; body = t["body"]
        out["need_r2"].append(ridge_r2(z[m], 1 - body[..., 0][m]))
        out["dmg_r2"].append(ridge_r2(z[m], body[..., 1:5].sum(-1)[m]))
        # E3: -d/dt of the body model's prediction error (smoothed over 5 steps) and d/dt of policy confidence
        err = t["bm_err"]; lg = t["logits"]; conf = np.exp(lg - lg.max(-1, keepdims=True)); conf = (conf / conf.sum(-1, keepdims=True)).max(-1)
        k = 5
        def smooth(x):
            c = np.cumsum(np.pad(x, ((k, 0), (0, 0))), 0); return (c[k:] - c[:-k]) / k
        dv_err = -(smooth(err)[1:] - smooth(err)[:-1]); dv_conf = smooth(conf)[1:] - smooth(conf)[:-1]
        zz = z[1:1 + dv_err.shape[0]]; mm = m[1:1 + dv_err.shape[0]] & m[:dv_err.shape[0]]
        rng = np.random.default_rng(1)
        for sig, key in ((dv_err, "val_err"), (dv_conf, "val_conf")):
            s_ = sig[mm]
            cors = [abs(np.corrcoef(zz[..., j][mm], s_)[0, 1]) for j in range(z.shape[-1])]
            out[key].append(max(cors))
            perm = rng.permutation(zz.shape[0])                    # shuffle time, keep each env's z marginal
            zs = zz[perm]
            out[key + "_null"].append(max(abs(np.corrcoef(zs[..., j][mm], s_)[0, 1]) for j in range(z.shape[-1])))
    return {k: (float(np.mean(v)) if v else float("nan")) for k, v in out.items()}


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/e42/runs"
    arms = load(root)
    print(f"{'arm':14s} {'n':>2s} {'deployed ALONE':>18s} {'life':>6s}")
    for a, rs in arms.items():
        l = lv(rs); life = np.array([r["deployed"]["mean_life"] for r in rs])
        print(f"{a:14s} {len(rs):2d} {l.mean():+.4f} ± {l.std(ddof=1) if len(l) > 1 else 0:.4f} {life.mean():6.1f}")
    print("\n=== E1 honest distress (early -> late in each life) ===")
    for a in ("care_learned", "care_blind", "care_none"):
        if a not in arms:
            continue
        rs = arms[a]
        g_e = [_early(r["logs"], "cry_needy") - _early(r["logs"], "cry_sated") for r in rs]
        g_l = [_late(r["logs"], "cry_needy") - _late(r["logs"], "cry_sated") for r in rs]
        t_e = [_early(r["logs"], "tend_given_cry") - _early(r["logs"], "tend_given_silent") for r in rs]
        t_l = [_late(r["logs"], "tend_given_cry") - _late(r["logs"], "tend_given_silent") for r in rs]
        tr_e = [_early(r["logs"], "tend_rate") for r in rs]; tr_l = [_late(r["logs"], "tend_rate") for r in rs]
        cr = [_late(r["logs"], "cry_rate") for r in rs]
        print(f"{a:14s} cry(needy)-cry(sated): {np.nanmean(g_e):+.3f} -> {np.nanmean(g_l):+.3f} | tend(cry)-tend(silent): "
              f"{np.nanmean(t_e):+.3f} -> {np.nanmean(t_l):+.3f} | tend rate {np.nanmean(tr_e):.3f} -> {np.nanmean(tr_l):.3f} "
              f"(weaning) | cry rate late {np.nanmean(cr):.3f}")
    print("\n=== E2/E3 affect readouts on the deployed child (alone) ===")
    for a in arms:
        r = affect_readouts(root, a)
        print(f"{a:14s} need R^2 from z {r['need_r2']:+.3f} | damage R^2 {r['dmg_r2']:+.3f} | valence: |corr| z vs -d(body-model err) "
              f"{r['val_err']:.3f} (null {r['val_err_null']:.3f}), vs d(policy confidence) {r['val_conf']:.3f} (null {r['val_conf_null']:.3f})")
    print("\n=== E4 internalisation: deployed ALONE ===")
    if "care_learned" in arms:
        L = lv(arms["care_learned"])
        for c in ("care_none", "care_blind", "plain_ppo"):
            if c in arms:
                print(f"care_learned {L.mean():+.4f} vs {c} {lv(arms[c]).mean():+.4f}: d = {d(L, lv(arms[c])):+.2f}")
    print("\n=== X1' adaptation when food turns poisonous (weights frozen) ===")
    for a in arms:
        pr = [json.load(open(f)).get("ADAPT") for f in sorted((Path(root) / a).glob("*_probes.json"))]
        pr = [p for p in pr if p and "poison_live" in p]
        for cond in ("poison_live", "poison_frozen", "poison_live_zlesion"):
            pr_all = pr
            pr = [p for p in pr_all if cond in p]
            if not pr:
                pr = pr_all
                continue
            dl = np.array([p[cond]["L_late"] - p[cond]["L_pre"] for p in pr])
            fd = np.array([p[cond]["food_step_late"] - p[cond]["food_step_pre"] for p in pr])
            print(f"{a:14s} {cond:14s}: late-minus-before {dl.mean():+.4f} | food-stepping change {np.nanmean(fd):+.3f} "
                  f"| L pre {np.mean([p[cond]['L_pre'] for p in pr]):+.3f} early {np.mean([p[cond]['L_early'] for p in pr]):+.3f} "
                  f"late {np.mean([p[cond]['L_late'] for p in pr]):+.3f}")
            pr = pr_all


def thesis_lesion(root):
    """Is emotion USED to understand a changing world? poison adaptation with z intact vs z zeroed."""
    arms = load(root)
    print("\n=== THESIS: adaptation to poisoned food with the affect channel intact vs lesioned ===")
    for a in arms:
        pr = [json.load(open(f)).get("ADAPT") for f in sorted((Path(root) / a).glob("*_probes.json"))]
        pr = [p for p in pr if p and "poison_live_zlesion" in p]
        if not pr:
            continue
        L = np.array([p["poison_live"]["L_late"] - p["poison_live"]["L_early"] for p in pr])
        Z = np.array([p["poison_live_zlesion"]["L_late"] - p["poison_live_zlesion"]["L_early"] for p in pr])
        fL = np.array([p["poison_live"]["food_step_late"] - p["poison_live"]["food_step_pre"] for p in pr])
        fZ = np.array([p["poison_live_zlesion"]["food_step_late"] - p["poison_live_zlesion"]["food_step_pre"] for p in pr])
        dd = (L - Z).mean() / (L - Z).std(ddof=1) if len(L) > 1 and (L - Z).std(ddof=1) > 0 else float("nan")
        print(f"{a:14s} within-life improvement after poisoning: z intact {L.mean():+.4f} vs z lesioned {Z.mean():+.4f} "
              f"(paired d {dd:+.2f}) | food-avoidance learned: {np.nanmean(fL):+.3f} vs {np.nanmean(fZ):+.3f}")


if __name__ == "__main__":
    main()
    thesis_lesion(sys.argv[1] if len(sys.argv) > 1 else "results/e42/runs")
