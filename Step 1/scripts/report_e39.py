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


if __name__ == "__main__":
    main()
