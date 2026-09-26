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


if __name__ == "__main__":
    main()
