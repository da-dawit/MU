"""Verdicts for ADR-E39 (math/07 §5). Reads results/e39/runs/<arm>/*_seed*.json.

D'  learned >= best constant - 1 sd  AND  learned > random (d > 0.8)
M'  the learned parent's shaping moves from its init toward the region the fixed arms say is good
G2  development: sched_down vs fixed_hi (> 3 sd => the right amount of help depends on development)
plus the uncertainty-v2 readouts (math/05 b, c) and the deliberation re-run (depth as an action).
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from report_e38 import load, lv, d, z_reads_uncertainty, approach_uncertain   # noqa: E402


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/e39/runs"
    arms = load(root)
    print(f"{'arm':16s} {'n':>2s} {'level':>16s} {'life':>7s}  runs needed")
    for a, rs in arms.items():
        l = lv(rs); life = np.array([r["deployed"]["mean_life"] for r in rs])
        print(f"{a:16s} {len(rs):2d} {l.mean():+.4f} ± {l.std(ddof=1) if len(l) > 1 else 0:.4f} {life.mean():7.1f}  "
              f"{'1 (learns online)' if a == 'fam_learned' else ''}")
    const = {a: lv(r) for a, r in arms.items() if a in ("fam_none", "fam_fixed_hi", "fam_fixed_max")}
    if const and "fam_learned" in arms:
        bc = max(const, key=lambda a: const[a].mean()); L = lv(arms["fam_learned"])
        sd = const[bc].std(ddof=1)
        ok = L.mean() >= const[bc].mean() - sd
        print(f"\nD' learned {L.mean():+.4f} vs best constant {bc} {const[bc].mean():+.4f} (1 sd {sd:.4f}): "
              f"diff {L.mean() - const[bc].mean():+.4f}, d = {d(L, const[bc]):+.2f} -> {'MATCHES/BEATS' if ok else 'BELOW'}")
        if "fam_random" in arms:
            R = lv(arms["fam_random"])
            print(f"   learned vs random: diff {L.mean() - R.mean():+.4f}, d = {d(L, R):+.2f} -> {'PASS' if d(L, R) > 0.8 else 'FAIL'}")
        f0, f1 = [], []
        for r in arms["fam_learned"]:
            p0, p1 = r["per_gen"][0]["parent"], r["per_gen"][-2]["parent"] if len(r["per_gen"]) > 1 else r["per_gen"][0]["parent"]
            if p0.get("shape_mean_first") and p1.get("shape_mean_last"):
                f0.append(p0["shape_mean_first"]); f1.append(p1["shape_mean_last"])
        if f0:
            print(f"M' learned shaping (food gift, hazard gift, protection): start {np.round(np.mean(f0, 0), 3).tolist()} -> "
                  f"end of learning {np.round(np.mean(f1, 0), 3).tolist()}  (fixed_hi = [0.2, 0.2, 0.8])")
    if "fam_sched_down" in arms and "fam_fixed_hi" in arms:
        S, H = lv(arms["fam_sched_down"]), lv(arms["fam_fixed_hi"])
        sd = np.mean([S.std(ddof=1), H.std(ddof=1)])
        print(f"\nG2 DEVELOPMENT: weaning (hi->0) {S.mean():+.4f} vs constant hi {H.mean():+.4f}: diff {S.mean() - H.mean():+.4f} "
              f"vs 3 sd {3 * sd:.4f} -> {'the right help depends on development' if S.mean() - H.mean() > 3 * sd else 'no development effect detected'}")
        if "fam_sched_up" in arms:
            Up = lv(arms["fam_sched_up"])
            print(f"   ramp-up (0->hi) {Up.mean():+.4f}")
    for a in ("fam_learned", "fam_none"):
        r2, jump = z_reads_uncertainty(root, a)
        if r2 is not None:
            print(f"math/05 (c) {a}: R^2(z -> U v2 in view) = {r2:.3f} (> 0.3 pre-registered); |dz| after flip / baseline = {jump}")
        for name, (ph, pl_, nh, nl) in approach_uncertain(root, a).items():
            print(f"math/05 (b) {a} {name}: step onto it when unchecked {ph:.3f} (n={nh}) vs checked {pl_:.3f} (n={nl}) -> {ph / max(pl_, 1e-9):.2f}x")
    if "deliberate" in arms:
        rs = arms["deliberate"]
        dp = [e.get("plan_depth") for r in rs for g in r["logs"] for e in g if e.get("plan_depth") is not None]
        print(f"\nDELIBERATION (depth = learned action): level {lv(rs).mean():+.4f}, depth mean {np.mean(dp):.2f} "
              f"(first 10% {np.mean(dp[:max(1, len(dp) // 10)]):.2f} -> last 10% {np.mean(dp[-max(1, len(dp) // 10):]):.2f})")




# ---------------- math/08 battery ----------------
def _probes(root, arm):
    return [json.load(open(f)) for f in sorted((Path(root) / arm).glob("*_probes.json"))]


def battery(root, cands=("plain_ppo", "life_none", "life_fixed_hi", "life_learned", "life_learned_noapp",
                         "fam_none", "fam_fixed_hi", "fam_learned")):
    arms = [a for a in cands if (Path(root) / a).exists()]
    print("\n=== math/08 EMERGENT BATTERY (weights frozen at test) ===")
    X = {}
    for a in arms:
        pr = [p["ADAPT"] for p in _probes(root, a) if "ADAPT" in p]
        if not pr:
            continue
        X[a] = pr
        for cond in ("live", "frozen"):
            rec = np.array([p[cond]["L_late"] - p[cond]["L_pre"] for p in pr])         # deficit after adapting
            imp = np.array([p[cond]["L_late"] - p[cond]["L_early"] for p in pr])       # within-life improvement
            hz = np.array([p[cond]["haz_step_early"] - p[cond]["haz_step_pre"] for p in pr])
            print(f"X1/X2 {a:13s} {cond:6s}: late-minus-before {rec.mean():+.4f} ± {rec.std():.4f} | late-minus-early {imp.mean():+.4f} | hazard-step rise after flip "
                  f"{np.nanmean(hz):+.3f} | L pre {np.mean([p[cond]['L_pre'] for p in pr]):+.3f} early "
                  f"{np.mean([p[cond]['L_early'] for p in pr]):+.3f} late {np.mean([p[cond]['L_late'] for p in pr]):+.3f}")
    if "plain_ppo" in X:
        P = np.array([p["frozen"]["L_late"] - p["frozen"]["L_pre"] for p in X["plain_ppo"]])
        Ph = np.array([p["frozen"]["haz_step_early"] - p["frozen"]["haz_step_pre"] for p in X["plain_ppo"]])
        for a in X:
            if a == "plain_ppo":
                continue
            F_ = np.array([p["frozen"]["L_late"] - p["frozen"]["L_pre"] for p in X[a]])
            Fh = np.array([p["frozen"]["haz_step_early"] - p["frozen"]["haz_step_pre"] for p in X[a]])
            print(f"   X1 {a} (tables frozen) vs plain: late-minus-before d = {d(F_, P):+.2f} {'PASS' if d(F_, P) > 0.8 else ''} | "
                  f"X2 checking d = {d(Fh, Ph):+.2f} {'PASS' if d(Fh, Ph) > 0.8 else ''}")
    # X3 calibrated fear
    for a in arms:
        pr = _probes(root, a)
        if not pr:
            continue
        gh = [p["C5"]["base"]["behaviors"].get("guarded_approach_hungry") for p in pr]
        gf = [p["C5"]["base"]["behaviors"].get("guarded_approach_full") for p in pr]
        gate = np.nanmean(np.array(gh, float) - np.array(gf, float))
        resp = []
        for f in sorted((Path(root) / a).glob("*_traces.npz")):
            t = np.load(f); z = t["z"]; c = t["contact"].astype(bool); S = z.shape[0]
            ts, bs = np.nonzero(c[1:S - 5]); ts = ts + 1
            if len(ts) > 20:
                ev = np.linalg.norm(z[ts + 5, bs] - z[ts - 1, bs], axis=-1).mean()
                rng = np.random.default_rng(0); rt = rng.integers(1, S - 5, 4000); rb = rng.integers(0, z.shape[1], 4000)
                resp.append(ev / max(np.linalg.norm(z[rt + 5, rb] - z[rt - 1, rb], axis=-1).mean(), 1e-9))
        print(f"X3 {a:13s}: hunger-gated risk (guarded food, hungry - full) {gate:+.3f} | z response at hazard contact "
              f"{np.mean(resp) if resp else float('nan'):.2f}x baseline")
    # X4 legible emotion
    for a in ("life_none", "life_fixed_hi", "life_learned", "life_learned_noapp", "life_random",
              "fam_none", "fam_fixed_hi", "fam_learned", "fam_random"):
        rows = []
        for f in sorted((Path(root) / a).glob("family_seed*.json")):
            if f.name.endswith(("_criteria.json", "_probes.json")):
                continue
            r = json.load(open(f))
            for pg in r["per_gen"]:
                W = pg.get("windows", [])
                for w0, w1 in zip(W, W[1:]):
                    for i in range(len(w0["L"])):
                        rows.append(w0["z"][i] + [w0["L"][i], w1["L"][i] - w0["L"][i]])
        if len(rows) < 50:
            continue
        A = np.array(rows); Z, L, y = A[:, :-2], A[:, -2:-1], A[:, -1]
        def cv_r2(Xf, yv, k=5, lam=1e-2):
            idx = np.random.default_rng(1).permutation(len(yv)); folds = np.array_split(idx, k); ss = []
            pred = np.zeros_like(yv)
            for fo in folds:
                tr = np.setdiff1d(idx, fo); Xt = np.c_[Xf[tr], np.ones(len(tr))]
                wv = np.linalg.solve(Xt.T @ Xt + lam * np.eye(Xt.shape[1]), Xt.T @ yv[tr])
                pred[fo] = np.c_[Xf[fo], np.ones(len(fo))] @ wv
            return 1 - ((yv - pred) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
        r_L = cv_r2(L, y); r_LZ = cv_r2(np.c_[L, Z], y); dr = r_LZ - r_L
        null = [cv_r2(np.c_[L, Z[np.random.default_rng(s).permutation(len(Z))]], y) - r_L for s in range(200)]
        pval = float((np.array(null) >= dr).mean())
        print(f"X4 {a:13s}: next-window progress R^2 from level {r_L:+.3f}, from level + z {r_LZ:+.3f}; "
              f"z adds {dr:+.3f} (permutation p = {pval:.3f}, n = {len(y)})")


def life_report(root):
    """math/09 P1-P3 and the E39 tests on the born-fresh (life_*) arms."""
    arms = load(root)
    life = {a: r for a, r in arms.items() if a.startswith("life_") or a == "plain_ppo"}
    if not life:
        return
    print(f"\n=== ADR-E41: born, raised, grown up, becomes the parent ===")
    print(f"{'arm':20s} {'n':>2s} {'deployed level':>18s}   gen0 -> last (children's mean, held-out)   P1 d")
    gains = {}
    for a, rs in life.items():
        l = lv(rs)
        g0 = np.array([r["per_gen"][0]["parent"].get("sibling_final_mean", np.nan) for r in rs if "parent" in r["per_gen"][0]])
        gL = np.array([r["per_gen"][-1]["parent"].get("sibling_final_mean", np.nan) for r in rs if "parent" in r["per_gen"][-1]])
        if a == "plain_ppo":
            g0 = np.array([r["per_gen"][0]["final_eval"]["level"] for r in rs]); gL = np.array([r["per_gen"][-1]["final_eval"]["level"] for r in rs])
        diff = gL - g0; gains[a] = diff
        dd = diff.mean() / diff.std(ddof=1) if len(diff) > 1 and diff.std(ddof=1) > 0 else float("nan")
        print(f"{a:20s} {len(rs):2d} {l.mean():+.4f} ± {l.std(ddof=1) if len(l) > 1 else 0:.4f}   "
              f"{np.nanmean(g0):+.4f} -> {np.nanmean(gL):+.4f} (gain {np.nanmean(diff):+.4f})   {dd:+.2f}")
    if "life_learned" in gains:
        print(f"P1 (induced, not copied): life_learned generational gain {gains['life_learned'].mean():+.4f} "
              f"(paired d above; pass if > 0.8)")
    if "life_learned" in gains and "life_learned_noapp" in gains:
        print(f"P2 (the grown child's life matters): gain with appraisal {gains['life_learned'].mean():+.4f} vs without "
              f"{gains['life_learned_noapp'].mean():+.4f}, d = {d(gains['life_learned'], gains['life_learned_noapp']):+.2f}")
    if "life_none" in gains:
        print(f"P3 (no parenting, no gain): life_none gain {gains['life_none'].mean():+.4f} (expected ~0)")
    const = {a: lv(life[a]) for a in ("life_none", "life_fixed_hi") if a in life}
    if const and "life_learned" in life:
        bc = max(const, key=lambda a: const[a].mean()); L = lv(life["life_learned"])
        print(f"D' life_learned {L.mean():+.4f} vs best constant {bc} {const[bc].mean():+.4f}: d = {d(L, const[bc]):+.2f}"
              + (f"; vs random d = {d(L, lv(life['life_random'])):+.2f}" if "life_random" in life else "")
              + (f"; vs plain d = {d(L, lv(life['plain_ppo'])):+.2f}" if "plain_ppo" in life else ""))
    if "life_wean" in life and "life_fixed_hi" in life:
        S, H = lv(life["life_wean"]), lv(life["life_fixed_hi"])
        print(f"G2 weaning within a life {S.mean():+.4f} vs constant hi {H.mean():+.4f}: d = {d(S, H):+.2f}")
    if "life_deliberate" in life:
        rs = life["life_deliberate"]
        dp = [e.get("plan_depth") for r in rs for g in r["logs"] for e in g if e.get("plan_depth") is not None]
        print(f"deliberation (depth as action, life setting): level {lv(rs).mean():+.4f}" + (f", depth {np.mean(dp):.2f}" if dp else ""))


if __name__ == "__main__":
    main()
    life_report(sys.argv[1] if len(sys.argv) > 1 else "results/e39/runs")
    battery(sys.argv[1] if len(sys.argv) > 1 else "results/e39/runs")
