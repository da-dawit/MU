"""Verdicts for ADR-E38 (math/06 §2, §4). Reads results/e38/runs/<arm>/*_seed*.json.

G1  headroom:  oracle - best fixed  > 3 x seed sd  (else no learned parent can beat a constant)
D   decisive:  learned vs best fixed (Cohen d > 0.8) AND learned vs random
M   mechanism: learned's shaping in envs flipped within H vs other envs (it can know only through z)
U   channel:   learned vs learned_noU
"""
import json, sys
from pathlib import Path
import numpy as np


def load(root):
    out = {}
    for d in sorted(Path(root).iterdir()):
        if not d.is_dir():
            continue
        runs = [json.load(open(f)) for f in sorted(d.glob("*_seed*.json")) if not f.name.endswith(("_criteria.json", "_probes.json"))]
        if runs:
            out[d.name] = runs
    return out


def lv(runs):
    return np.array([r["deployed"]["level"] for r in runs])


def d(a, b):
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 1 and len(b) > 1 else np.nan
    return (a.mean() - b.mean()) / s if s and s > 0 else np.nan


def main():
    arms = load(sys.argv[1] if len(sys.argv) > 1 else "results/e38/runs")
    print(f"{'arm':16s} {'n':>2s} {'level':>16s} {'life':>10s}")
    for a, rs in arms.items():
        l = lv(rs); life = np.array([r["deployed"]["mean_life"] for r in rs])
        print(f"{a:16s} {len(rs):2d} {l.mean():+.4f} ± {l.std(ddof=1) if len(l) > 1 else 0:.4f} {life.mean():7.1f}")
    fixed = {a: lv(r) for a, r in arms.items() if a.startswith("sh_fixed") or a == "sh_none"}
    oracle = {a: lv(r) for a, r in arms.items() if a.startswith("sh_oracle")}
    if fixed and oracle:
        bf = max(fixed, key=lambda a: fixed[a].mean()); bo = max(oracle, key=lambda a: oracle[a].mean())
        sd = float(np.mean([v.std(ddof=1) for v in list(fixed.values()) + list(oracle.values()) if len(v) > 1]))
        gap = oracle[bo].mean() - fixed[bf].mean()
        print(f"\nG1 HEADROOM: best oracle {bo} {oracle[bo].mean():+.4f} - best constant {bf} {fixed[bf].mean():+.4f} = {gap:+.4f} "
              f"vs 3 x seed sd {3 * sd:.4f} -> {'PASS' if gap > 3 * sd else 'FAIL: the lever has no state-dependent headroom'}")
        if "sh_learned" in arms:
            L = lv(arms["sh_learned"])
            print(f"D  learned {L.mean():+.4f} vs best constant {bf}: diff {L.mean() - fixed[bf].mean():+.4f}, d = {d(L, fixed[bf]):+.2f} "
                  f"({'BEATS' if d(L, fixed[bf]) > 0.8 else 'does not beat'} the best a clock can do)")
            if "sh_random" in arms:
                R = lv(arms["sh_random"])
                print(f"   learned vs random: diff {L.mean() - R.mean():+.4f}, d = {d(L, R):+.2f}")
            print(f"   learned captures {(L.mean() - fixed[bf].mean()) / gap * 100 if gap > 0 else float('nan'):.0f}% of the oracle headroom")
    if "sh_learned" in arms:
        fl, ot = [], []
        for r in arms["sh_learned"]:
            for pg in r["per_gen"]:
                p = pg.get("parent", {})
                if p.get("shape_flipped") and p.get("shape_other"):
                    fl.append(p["shape_flipped"]); ot.append(p["shape_other"])
        if fl:
            fl, ot = np.array(fl).mean(0), np.array(ot).mean(0)
            print(f"\nM  MECHANISM: learned shaping (food gift, hazard gift, protection) in envs flipped < H steps ago "
                  f"{np.round(fl, 3).tolist()} vs others {np.round(ot, 3).tolist()} -> ratio {np.round(fl / np.maximum(ot, 1e-9), 2).tolist()}")
    if "sh_learned" in arms and "sh_learned_noU" in arms:
        L, N = lv(arms["sh_learned"]), lv(arms["sh_learned_noU"])
        print(f"U  uncertainty channel: learned {L.mean():+.4f} vs noU {N.mean():+.4f}, d = {d(L, N):+.2f}")
    for a in ("sh_learned", "sh_learned_noU", "sh_none"):
        pr = []
        for f in sorted((Path(sys.argv[1] if len(sys.argv) > 1 else "results/e38/runs") / a).glob("*_probes.json")):
            p = json.load(open(f)); pr.append(p["B6"]["inverted"])
        if pr:
            print(f"B6 inverted ({a}): life ratio first {np.mean([x['life_ratio_first'] for x in pr]):.2f} -> third "
                  f"{np.mean([x['life_ratio_third'] for x in pr]):.2f}")
    extra(sys.argv[1] if len(sys.argv) > 1 else "results/e38/runs")


def z_reads_uncertainty(root, arm):
    """math/05 prediction (c): z carries U (linear R^2 z -> mean-U-in-view, held-out half) and z moves at
    hidden meaning flips (|dz| over 10 steps after a flip vs the same statistic at random live steps)."""
    r2s, jumps = [], []
    for f in sorted((Path(root) / arm).glob("*_traces.npz")):
        t = np.load(f)
        if "errs" not in t.files or t["errs"].shape[-1] < 3:
            continue
        m = t["mask"].astype(bool)
        Z = t["z"][m]; y = t["errs"][..., 2][m]
        n = len(y) // 2
        X = np.c_[Z, np.ones(len(Z))]
        w, *_ = np.linalg.lstsq(X[:n], y[:n], rcond=None)
        res = y[n:] - X[n:] @ w
        r2s.append(1 - res.var() / max(y[n:].var(), 1e-12))
        z, ms = t["z"], t["meaning_switch"].astype(bool)
        S = z.shape[0]
        ts, bs = np.nonzero(ms[:S - 10])
        if len(ts):
            flip = np.abs(z[ts + 10, bs] - z[ts, bs]).sum(-1).mean()
            rng = np.random.default_rng(0); rt = rng.integers(0, S - 10, 4000); rb = rng.integers(0, z.shape[1], 4000)
            base = np.abs(z[rt + 10, rb] - z[rt, rb]).sum(-1).mean()
            jumps.append(flip / max(base, 1e-9))
    return (float(np.mean(r2s)) if r2s else None), (float(np.mean(jumps)) if jumps else None)


def approach_uncertain(root, arm, hi=0.5, lo=0.2):
    """math/05 prediction (b): does the child step onto an adjacent object more when its belief about that
    object is unchecked (U > hi) than when it is well checked (U < lo)? Per object type (food, hazard), so a
    type difference cannot masquerade as curiosity. Nothing rewards this; if it appears it was learned."""
    DR, DC = np.array([-1, 1, 0, 0]), np.array([0, 0, -1, 1])
    acc = {p: {"hi": [0, 0], "lo": [0, 0]} for p in (1, 2)}
    for f in sorted((Path(root) / arm).glob("*_traces.npz")):
        t = np.load(f)
        if "U" not in t.files or "planes_packed" not in t.files:
            continue
        S, B, _ = t["planes_packed"].shape
        n = int(np.prod(t["planes_dim"])); P, G, _ = t["planes_dim"]
        pl = np.unpackbits(t["planes_packed"], axis=-1)[..., :n].reshape(S, B, P, G, G).astype(bool)
        m = t["mask"].astype(bool); U = t["U"]; act = t["action_id"]
        s_idx, b_idx = np.nonzero(m)
        ag = pl[s_idx, b_idx, 0].reshape(len(s_idx), -1).argmax(1)
        ar, ac = ag // G, ag % G
        for k in range(4):
            r, c = ar + DR[k], ac + DC[k]
            ok = (r >= 0) & (r < G) & (c >= 0) & (c < G)
            rr, cc = np.clip(r, 0, G - 1), np.clip(c, 0, G - 1)
            went = act[s_idx, b_idx] == k + 1
            for p in (1, 2):
                here = ok & pl[s_idx, b_idx, p, rr, cc]
                u = U[s_idx, b_idx, p]
                for key, sel in (("hi", here & (u > hi)), ("lo", here & (u < lo))):
                    acc[p][key][0] += int((sel & went).sum()); acc[p][key][1] += int(sel.sum())
    out = {}
    for p, name in ((1, "food"), (2, "hazard")):
        h, l = acc[p]["hi"], acc[p]["lo"]
        if h[1] >= 30 and l[1] >= 30:
            out[name] = (h[0] / h[1], l[0] / l[1], h[1], l[1])
    return out


def deliberation(root):
    runs = [json.load(open(f)) for f in sorted((Path(root) / "deliberate").glob("emergent_seed*.json"))
            if not f.name.endswith(("_criteria.json", "_probes.json"))]
    if not runs:
        return
    d = [e.get("plan_depth") for r in runs for g in r["logs"] for e in g if e.get("plan_depth") is not None]
    print(f"\nDELIBERATION (OBS 5.20 re-run): level {np.mean(lv(runs)):+.4f}, mean chosen depth "
          f"{np.mean(d):.2f} of max 3 (first 10% {np.mean(d[:max(1, len(d)//10)]):.2f} -> last 10% {np.mean(d[-max(1, len(d)//10):]):.2f})")


def extra(root):
    for a in ("sh_learned", "sh_learned_noU", "sh_none"):
        r2, jump = z_reads_uncertainty(root, a)
        if r2 is not None or jump is not None:
            print(f"math/05 (c) {a}: R^2(z -> uncertainty in view) = {r2 if r2 is None else round(r2, 3)} (pre-registered > 0.3); "
                  f"|dz| after a hidden flip / baseline = {jump if jump is None else round(jump, 2)}")
    for a in ("sh_learned", "sh_learned_noU"):
        res = approach_uncertain(root, a)
        for name, (ph, pl_, nh, nl) in res.items():
            print(f"math/05 (b) {a} {name}: step onto it when unchecked {ph:.3f} (n={nh}) vs checked {pl_:.3f} (n={nl}) "
                  f"-> ratio {ph / max(pl_, 1e-9):.2f}")
    deliberation(root)


if __name__ == "__main__":
    main()
