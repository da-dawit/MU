"""Verdicts for ADR-E43 social referencing (math/11 §5), plus the E42 readouts on the same arms."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from report_e38 import load, lv, d          # noqa: E402
import report_e42                           # noqa: E402


def gen_gain(r):
    pg = r["per_gen"]
    if "sibling_final_mean" in pg[0].get("parent", {}):
        return pg[-1]["parent"]["sibling_final_mean"] - pg[0]["parent"]["sibling_final_mean"]
    return pg[-1]["final_eval"]["level"] - pg[0]["final_eval"]["level"]


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/e43/runs"
    report_e42.main.__globals__["sys"].argv = [sys.argv[0], root]
    report_e42.main(); report_e42.thesis_lesion(root)
    arms = load(root)
    print("\n=== S1 generational gain (children of parents who have lived vs generation 0; nothing is copied) ===")
    G = {}
    for a, rs in arms.items():
        g = np.array([gen_gain(r) for r in rs]); G[a] = g
        dd = g.mean() / g.std(ddof=1) if len(g) > 1 and g.std(ddof=1) > 0 else float("nan")
        print(f"{a:14s} gain {g.mean():+.4f} ± {g.std(ddof=1) if len(g) > 1 else 0:.4f}  paired d {dd:+.2f}")
    for sys_arm, ctrls in (("ref_parent", ("ref_shuffled", "care_learned")),
                           ("cliff_parent", ("cliff_shuffled", "cliff_care")), ("cliff_care", ("cliff_care_reset",))):
        for c in ctrls:
            if sys_arm in G and c in G:
                print(f"   {sys_arm} vs {c}: d = {d(G[sys_arm], G[c]):+.2f}")
    print("\n=== S2' visual cliff: early-life hits from the NOVEL hazard, generations whose parent has lived (g >= 1) ===")
    H = {}
    for a, rs in arms.items():
        v = []
        for r in rs:
            e = [np.mean([x["novel_contacts"] for x in gl[:max(1, len(gl) // 3)] if "novel_contacts" in x]) for gl in r["logs"][1:]]
            if e and all(x == x for x in e):
                v.append(float(np.mean(e)))
        if v:
            H[a] = np.array(v); print(f"{a:16s} {H[a].mean():6.1f} ± {H[a].std(ddof=1) if len(v) > 1 else 0:.1f} hits per update (n={len(v)})")
    for c in ("cliff_shuffled", "cliff_care"):
        if "cliff_parent" in H and c in H:
            print(f"   cliff_parent vs {c}: d = {d(-H['cliff_parent'], -H[c]):+.2f} (positive = fewer hits with the real parent)")
    print("\n=== S2/S3 understanding a change through the parent's emotion (poison, weights frozen) ===")
    for a in arms:
        pr = [json.load(open(f)).get("ADAPT") for f in sorted((Path(root) / a).glob("*_probes.json"))]
        pr = [p for p in pr if p and "poison_live_parent" in p]
        if not pr:
            continue
        def imp(c): return np.array([p[c]["L_late"] - p[c]["L_early"] for p in pr])
        def food(c): return np.array([p[c]["food_step_late"] - p[c]["food_step_pre"] for p in pr])
        A, P, S, Z = imp("poison_live"), imp("poison_live_parent"), imp("poison_live_shuffled"), imp("poison_live_parent_zlesion")
        print(f"{a:14s} recovery alone {A.mean():+.4f} | parent watching {P.mean():+.4f} (paired d {((P-A).mean()/((P-A).std(ddof=1)+1e-12)):+.2f}) "
              f"| shuffled parent {S.mean():+.4f} | parent watching + child z lesioned {Z.mean():+.4f}")
        print(f"{'':14s} food-stepping change: alone {np.nanmean(food('poison_live')):+.3f} | parent {np.nanmean(food('poison_live_parent')):+.3f} "
              f"| shuffled {np.nanmean(food('poison_live_shuffled')):+.3f}")
    for sa, ca in (("cliff_parent", "cliff_care"),):
        if sa in arms and ca in arms:
            print(f"S4 deployed ALONE: {sa} {lv(arms[sa]).mean():+.4f} vs {ca} {lv(arms[ca]).mean():+.4f} d = {d(lv(arms[sa]), lv(arms[ca])):+.2f}")
    if "ref_parent" in arms and "care_learned" in arms:
        print(f"\nS4 deployed ALONE: ref_parent {lv(arms['ref_parent']).mean():+.4f} vs care_learned {lv(arms['care_learned']).mean():+.4f} "
              f"d = {d(lv(arms['ref_parent']), lv(arms['care_learned'])):+.2f}")


if __name__ == "__main__":
    main()
