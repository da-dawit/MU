"""Verdicts for the parallel emotion-memory batch (ADR-E46, math/14 §5). Usage:
    PYTHONPATH=. python scripts/report_pem.py results/pem/runs

  P1 parity        parallel vs plain PPO, per world: one-sided 90 % Welch lower bound of the difference > -0.02
  P2 one burn      a never-seen hazard, weights frozen: repeat contacts after the first, memory live vs frozen
  P3 dissociation  memory off removes P2 but not the body-state behaviour; emotion (z) off removes the body-state
                   behaviour but not most of P2 (Bechara et al. 1995, in an agent)
  P4 emotion tells memory   flip world, weights frozen, hidden inversion: recovery with the link vs cut (emoff) vs
                   the whole affect channel off (zlesion) vs memory frozen; poison: over-generalised doubt
  P5 plain cannot  plain PPO: live = frozen by construction (no fast memory)
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from report_e38 import load          # noqa: E402
from report_core import level, noninf, boot_ci   # noqa: E402

NAMES = ["plain", "plaingut", "parallel", "parallel_fixedq", "serial"]
LABEL = {"plain": "plain PPO", "plaingut": "plain + memory, direct (no emotion route)",
         "parallel": "PARALLEL emotion + memory", "parallel_fixedq": "parallel, emotion->memory link off",
         "serial": "serial (memory only through emotion)"}


def probes(root, arm):
    out = []
    for f in sorted((Path(root) / arm).glob("*_probes.json")):
        out.append(json.load(open(f)))
    return out


def m(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/pem/runs"
    A = load(root)
    for world in ("stable", "flip"):
        arms = [n for n in NAMES if f"pem_{n}_{world}" in A]
        if not arms:
            continue
        print(f"\n=================== {world.upper()} WORLD ===================")
        L = {n: level(root, f"pem_{n}_{world}", A[f"pem_{n}_{world}"])[0] for n in arms}
        print(f"{'arm':44s} {'n':>2s} {'level':>16s}   curve 10% / 50% / 100%")
        for n in arms:
            c = np.array([r["curves"][0]["perf"] for r in A[f"pem_{n}_{world}"]]).mean(0)
            at = lambda q: c[min(len(c) - 1, max(0, int(round(q * len(c))) - 1))]
            sd = L[n].std(ddof=1) if len(L[n]) > 1 else 0.0
            print(f"{LABEL[n]:44s} {len(L[n]):2d} {L[n].mean():+.4f} ± {sd:.4f}   {at(.1):+.3f} / {at(.5):+.3f} / {at(1.):+.3f}")
        if "plain" in L and "parallel" in L and len(L["plain"]) > 1 and len(L["parallel"]) > 1:
            diff, lb, ok = noninf(L["parallel"], L["plain"], 0.02)
            print(f"P1 parity ({world}): parallel - plain {diff:+.4f}, 90% LB {lb:+.4f} vs -0.02 -> {'PASS' if ok else 'FAIL'}")
        for n in arms:
            if n != "plain" and len(L[n]) > 1 and len(L.get("plain", [])) > 1:
                lo, hi = boot_ci(L[n], L["plain"]); print(f"   {LABEL[n]:44s} vs plain {L[n].mean() - L['plain'].mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")

        print(f"\nP2/P3 never-seen hazard, weights frozen ({world}). Memory measure: repeat contacts per env after the first;"
              f" emotion measures: rest(injured) - rest(healthy), food(hungry) - food(sated)")
        print(f"{'arm / condition':58s} {'repeats':>8s} {'after':>7s} {'rest diff':>10s} {'food diff':>10s}")
        for n in arms:
            P = [p["BURN"] for p in probes(root, f"pem_{n}_{world}") if "BURN" in p]
            if not P:
                continue
            for cond in ("live", "tables_frozen", "zlesion", "both_off"):
                if cond not in P[0]:
                    continue
                rep = m([p[cond]["contacts_after_first_per_env"] for p in P]); aft = m([p[cond]["after"] for p in P])
                rd = m([p[cond].get("rest_injured", np.nan) - p[cond].get("rest_healthy", np.nan) for p in P])
                fd = m([p[cond].get("food_hungry", np.nan) - p[cond].get("food_sated", np.nan) for p in P])
                print(f"{(LABEL[n] if cond == 'live' else '') :44s} {cond:13s} {rep:8.2f} {aft:7.3f} {rd:+10.3f} {fd:+10.3f}")

        if world == "flip":
            print("\nP4 hidden inversion at a known time, weights frozen (sham-corrected: L_late - sham L_late; haz/food step = rate of"
                  " stepping onto an adjacent hazard/food late after the switch; after inversion hazards FEED and food INJURES)")
            for n in arms:
                P = [p["ADAPT"] for p in probes(root, f"pem_{n}_{world}") if "ADAPT" in p]
                if not P:
                    continue
                sham = m([p["sham_live"]["L_late"] for p in P if "sham_live" in p])
                for cond in ("live", "live_emoff", "live_zlesion", "frozen", "poison_live", "poison_live_emoff"):
                    if cond not in P[0]:
                        continue
                    ll = m([p[cond]["L_late"] for p in P]); hs = m([p[cond]["haz_step_late"] for p in P]); fs = m([p[cond]["food_step_late"] for p in P])
                    print(f"{(LABEL[n] if cond == 'live' else ''):44s} {cond:18s} recovery {ll - sham:+.4f}   haz step {hs:.3f}   food step {fs:.3f}")


if __name__ == "__main__":
    main()
