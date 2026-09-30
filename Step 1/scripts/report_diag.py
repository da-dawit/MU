"""Verdicts for the ADR-E45 diagnostic batch (math/13). Usage: PYTHONPATH=. python scripts/report_diag.py results/diag/runs

  G1 floor            ours_gut non-inferior to plain (one-sided 90 % Welch LB of the difference > -0.02)
  G2 learning speed   level at 10 / 30 / 50 % of the one life (alone evaluations), ours_gut vs plain and vs ours_nocry
  G3 burned once      stepping onto an adjacent NEVER-SEEN hazard AFTER the first contact, weights frozen:
                      live vs the same agent with its one-contact memory frozen (drop > 0), z off in between; plain ~0
  G4 route            ours_gut vs plain_gut (the same gut handed straight to a plain actor)
  G5 memory           ground (bias-corrected one-contact memory) vs ground_ema (the old 30 %-per-contact memory)
  plus the component ladder (plain, ground, zroute, ours_nocry, ours) that locates the scaling gap of OBS 5.40
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from report_e38 import load, d          # noqa: E402
from report_core import level, noninf, boot_ci   # noqa: E402

ORDER = ["diag_plain", "diag_ground_ema", "diag_ground", "diag_zroute", "diag_ours_nocry", "diag_ours", "diag_ours_gut", "diag_ours_gut_both", "diag_plain_gut"]
LABEL = {"diag_plain": "plain PPO", "diag_ground_ema": "+ grounded perception, OLD 30% memory",
         "diag_ground": "+ grounded perception (sees body)", "diag_zroute": "body only via z (no grounding)",
         "diag_ours_nocry": "our child, no crying head", "diag_ours": "our child (+ crying head)",
         "diag_ours_gut": "our child + DEVELOPED GUT (via emotion)", "diag_ours_gut_both": "  ... + raw vision too",
         "diag_plain_gut": "CONTROL: plain + same gut, direct"}


def burn(root, arm):
    out = {}
    for f in sorted((Path(root) / arm).glob("*_probes.json")):
        p = json.load(open(f)).get("BURN")
        if p:
            for cond, v in p.items():
                out.setdefault(cond, []).append((v["before"], v["after"], v["n_before"], v["n_after"], v["envs_burned"]))
    return {c: np.array(v, float) for c, v in out.items()}


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/diag/runs"
    A = load(root)
    arms = [a for a in ORDER if a in A]
    L = {a: level(root, a, A[a])[0] for a in arms}
    C = {a: np.array([r["curves"][0]["perf"] for r in A[a]]) for a in arms}      # 10 alone evaluations over the one life
    print(f"{'arm':44s} {'n':>2s} {'level(256-1024)':>18s}   learning curve at 10% / 30% / 50% / 100%")
    at = lambda c, frac: c[min(len(c) - 1, max(0, int(round(frac * len(c))) - 1))]   # curve point nearest a fraction
    for a in arms:
        c = C[a].mean(0)
        print(f"{LABEL[a]:44s} {len(L[a]):2d} {L[a].mean():+.4f} ± {L[a].std(ddof=1) if len(L[a]) > 1 else 0:.4f}   "
              f"{at(c, .1):+.3f} / {at(c, .3):+.3f} / {at(c, .5):+.3f} / {at(c, 1.):+.3f}")
    P = "diag_plain"
    if P in L:
        print("\n--- component ladder: difference from plain PPO (95 % bootstrap CI) ---")
        for a in arms[1:]:
            lo, hi = boot_ci(L[a], L[P]); print(f"{LABEL[a]:44s} {L[a].mean() - L[P].mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    if "diag_ground" in L and "diag_ground_ema" in L:
        lo, hi = boot_ci(L["diag_ground"], L["diag_ground_ema"])
        print(f"\nG5 one-contact memory (first_full): ground vs ground_ema {L['diag_ground'].mean() - L['diag_ground_ema'].mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
    if "diag_ours_gut" in L and P in L:
        diff, lb, ok = noninf(L["diag_ours_gut"], L[P], 0.02)
        print(f"\nG1 floor: ours_gut vs plain diff {diff:+.4f}, 90% LB {lb:+.4f} vs -0.02 -> {'PASS (non-inferior within 0.02)' if ok else 'FAIL'}")
        e = lambda a: C[a][:, :max(1, int(round(0.3 * C[a].shape[1])))].mean(1)   # early: first 30 % of the life
        for ref in (P, "diag_ours_nocry"):
            if ref in C:
                lo, hi = boot_ci(e("diag_ours_gut"), e(ref))
                print(f"G2 learning speed (mean of the 10/20/30 % evaluations): ours_gut {e('diag_ours_gut').mean():+.4f} vs "
                      f"{LABEL[ref]} {e(ref).mean():+.4f}, d {d(e('diag_ours_gut'), e(ref)):+.2f} [{lo:+.4f}, {hi:+.4f}]")
    print("\n--- G3 burned once: stepping onto an adjacent NEVER-SEEN hazard AFTER the first contact, weights frozen ---")
    print("    (before the first contact the rate is 0 by construction; the counterfactual is the SAME agent with its")
    print("     one-contact memory frozen, same world and random numbers. drop = after(frozen) - after(live) > 0 => learned from one burn)")
    for a in arms:
        rows = []
        for f in sorted((Path(root) / a).glob("*_probes.json")):
            p = json.load(open(f)).get("BURN")
            if p and all(k in p for k in ("live", "tables_frozen", "zlesion")):
                rows.append((p["live"]["after"], p["tables_frozen"]["after"], p["zlesion"]["after"],
                             p["live"]["contacts_after_first_per_env"], p["tables_frozen"]["contacts_after_first_per_env"]))
        if not rows:
            continue
        R = np.array(rows); drop = R[:, 1] - R[:, 0]
        dz = drop.mean() / drop.std(ddof=1) if len(drop) > 1 and drop.std(ddof=1) > 0 else float("nan")
        print(f"{LABEL[a]:44s} after-rate live {R[:, 0].mean():.3f} | memory frozen {R[:, 1].mean():.3f} | z off {R[:, 2].mean():.3f}"
              f" | drop {drop.mean():+.3f} (dz {dz:+.2f}) | repeat contacts/env live {R[:, 3].mean():.2f} vs frozen {R[:, 4].mean():.2f}")
    if "diag_ours_gut" in A and "diag_plain_gut" in A:
        lo, hi = boot_ci(L["diag_ours_gut"], L["diag_plain_gut"])
        print(f"\nG4 route: ours_gut (gut through emotion) vs plain_gut (gut handed straight to the actor): "
              f"{L['diag_ours_gut'].mean() - L['diag_plain_gut'].mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
