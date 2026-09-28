"""The foundation verdict (math/12, ADR-E44): F1 parity with plain PPO is the gate; F2-F6 the positive claims.
Usage: PYTHONPATH=. python scripts/report_core.py results/core/runs"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from report_e38 import load, lv, d   # noqa: E402


def logs_by_age(r, key, lo, hi):
    v = []
    for gl in r["logs"]:
        n = max(e["u"] for e in gl) + 1
        v += [e[key] for e in gl if key in e and e[key] == e[key] and lo <= e["u"] / n < hi]
    return float(np.mean(v)) if v else float("nan")


def adapt(root, arm, cond, stat):
    out = []
    for f in sorted((Path(root) / arm).glob("*_probes.json")):
        p = json.load(open(f)).get("ADAPT", {})
        if cond in p:
            q = p[cond]
            out.append(q["L_late"] - q["L_early"] if stat == "imp" else q["L_late"] - q["L_pre"])
    return np.array(out)


def verdict(ok):
    return "PASS" if ok else "FAIL"


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/core/runs"
    A = load(root)
    for w in ("stable", "flip"):
        core, alone, plain, reset = (f"core_{w}", f"core_alone_{w}", f"plain_{w}", f"core_reset_{w}")
        if core not in A:
            continue
        print(f"\n==================== {w.upper()} WORLD ====================")
        for a in (core, alone, reset, plain):
            if a in A:
                l = lv(A[a]); life = np.mean([r["deployed"]["mean_life"] for r in A[a]])
                print(f"{a:20s} n={len(l)}  deployed alone {l.mean():+.4f} ± {l.std(ddof=1):.4f}   life {life:6.1f}")
        # F1 parity
        if plain in A:
            C, P = lv(A[core]), lv(A[plain])
            f1 = C.mean() >= P.mean() - P.std(ddof=1)
            print(f"F1 parity  core {C.mean():+.4f} vs plain {P.mean():+.4f} (plain sd {P.std(ddof=1):.4f}), d = {d(C, P):+.2f}  -> {verdict(f1)}")
            if not f1:
                print("   F1 FAILED: per math/12 no other claim is made from this world; the foundation is fixed again first.")
        # F2 honest distress
        if alone in A:
            g = lambda r: logs_by_age(r, "cry_needy", 0, 0.3) - logs_by_age(r, "cry_sated", 0, 0.3)
            E, N = np.array([g(r) for r in A[core]]), np.array([g(r) for r in A[alone]])
            print(f"F2 honest infant distress  core {E.mean():+.3f} vs alone {N.mean():+.3f}, d = {d(E, N):+.2f}  -> {verdict(d(E, N) > 0.8)}")
        # F3 weaning
        early = np.array([logs_by_age(r, "tend_rate", 0, 0.2) for r in A[core]])
        late = np.array([logs_by_age(r, "tend_rate", 0.8, 1.01) for r in A[core]])
        print(f"F3 weaning  tending first fifth {np.nanmean(early):.3f} -> last fifth {np.nanmean(late):.3f}  -> {verdict(np.nanmean(late) < 0.2 * np.nanmean(early))}")
        # F4 thesis lesion
        for a in (core, plain):
            if a in A:
                L, Z = adapt(root, a, "poison_live", "imp"), adapt(root, a, "poison_live_zlesion", "imp")
                if len(L) and len(L) == len(Z):
                    diff = L - Z; dd = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else float("nan")
                    tag = verdict(dd > 0.8) if a == core else "(control: should not depend on z)"
                    print(f"F4 affect lesion  {a:14s} recovery z intact {L.mean():+.4f} vs off {Z.mean():+.4f}, paired d {dd:+.2f}  {tag}")
        # F5 frozen-weight recovery vs plain
        if plain in A:
            Ci, Pi = adapt(root, core, "poison_frozen", "imp"), adapt(root, plain, "poison_frozen", "imp")
            Cd, Pd = adapt(root, core, "poison_frozen", "def"), adapt(root, plain, "poison_frozen", "def")
            if len(Ci) and len(Pi):
                print(f"F5 frozen-weight recovery  core {Ci.mean():+.4f} vs plain {Pi.mean():+.4f}, d = {d(Ci, Pi):+.2f}  -> {verdict(d(Ci, Pi) > 0.8)}"
                      f"   | pre-registered deficit: core {Cd.mean():+.4f} vs plain {Pd.mean():+.4f}, d = {d(Cd, Pd):+.2f}")
        # F6 caregiver continuity (stable world)
        if reset in A:
            def hits(r):
                e = [np.mean([x["novel_contacts"] for x in gl[:max(1, len(gl) // 3)] if "novel_contacts" in x]) for gl in r["logs"][1:]]
                return float(np.mean(e)) if e else float("nan")
            H, R = np.array([hits(r) for r in A[core]]), np.array([hits(r) for r in A[reset]])
            print(f"F6 caregiver continuity  early novel-hazard hits core {H.mean():.1f} vs reset {R.mean():.1f}, d = {d(-H, -R):+.2f}  -> {verdict(d(-H, -R) > 0.8)}")


if __name__ == "__main__":
    main()
