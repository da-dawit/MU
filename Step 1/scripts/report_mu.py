"""MU-1 verdicts (math/16 §5). Usage: PYTHONPATH=. python scripts/report_mu.py results/mu/runs [pem_runs_dir]

M0 zero training (life curve, deployed level vs the PPO-trained children) · M1/P2 one burn · M2 analogy (first approach
to a never-touched hazard, full vs no analogy) · P3 dissociation · M3/P4 flip-world recovery and the link · M4 the jump
(full vs no jump where the usual way fails) · M6 risk flips with need (fire_cooks) · U1 transfer · U4 belief.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from report_und import ms, paired      # noqa: E402

VARIANTS = ["full", "nojump", "noanalogy", "nolink"]


def runs(root, variant, world):
    return [json.load(open(f)) for f in sorted((Path(root) / f"mu_{variant}_{world}").glob("mu_seed*.json"))]


def ppo_levels(pem_dir, arm):
    return [json.load(open(f))["deployed"]["level"] for f in sorted((Path(pem_dir) / arm).glob("vanilla_seed?.json"))]


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/mu/runs"
    pem = sys.argv[2] if len(sys.argv) > 2 else ("results/pem_ckpt/runs" if Path("results/pem_ckpt/runs").exists()
                                                 else "results/pem_remote/pem/runs")
    for world in ("stable", "flip"):
        R = {v: runs(root, v, world) for v in VARIANTS}
        R = {v: r for v, r in R.items() if r}
        if not R:
            continue
        print(f"\n=================== MU-1, {world.upper()} WORLD ===================")
        print("M0 — no training at all: level over one life (first rollout -> last), deployed; PPO-trained children for scale")
        for v, rs in R.items():
            c = np.array([r["curves"][0]["perf"] for r in rs])
            print(f"  MU-1 {v:10s} life {ms(c[:, 0])} -> {ms(c[:, -1])}   deployed {ms([r['deployed']['level'] for r in rs])}"
                  f"   (n={len(rs)})")
        for arm in (f"pem_plain_{world}", f"pem_parallel_{world}"):
            lv = ppo_levels(pem, arm)
            if lv:
                print(f"  {arm:26s} deployed {ms(lv)} after 150 PPO updates x 256 envs x 128 steps")
        P = {v: [r["probes"] for r in rs if "probes" in r] for v, rs in R.items()}
        if "full" in P and P["full"]:
            F = P["full"]
            B = lambda p, c, k: p["BURN"][c].get(k, np.nan)
            print("\nM1/P2 one burn (repeat contacts after the first, never-seen hazard):")
            for v, PP in P.items():
                print(f"  {v:10s} live {ms([B(p, 'live', 'contacts_after_first_per_env') for p in PP])}"
                      f"  memory frozen {ms([B(p, 'tables_frozen', 'contacts_after_first_per_env') for p in PP])}"
                      f"  emotion off {ms([B(p, 'zlesion', 'contacts_after_first_per_env') for p in PP])}")
            print("M2 analogy — approach to the never-seen hazard BEFORE any contact (first_approach rate; lower = careful):")
            for v in ("full", "noanalogy"):
                if v in P:
                    print(f"  {v:10s} {ms([B(p, 'live', 'first_approach') for p in P[v]])}")
            if "noanalogy" in P:
                paired([B(a, 'live', 'first_approach') - B(b, 'live', 'first_approach') for a, b in zip(F, P['noanalogy'])],
                       "first approach: full - no analogy (negative = analogy made it careful)")
            if "noanalogy" in P and all("M2" in p for v in ("full", "noanalogy") for p in P[v]):
                for k, what in (("haz1", "hazards MOVE: the novel one resembles known hazards -> analogy should make it careful"),
                                ("haz0", "hazards STAND STILL: it resembles food and walls too -> analogy must not make it reckless")):
                    M = lambda p, k=k: p["M2"][k]["first_approach"]
                    print(f"  M2 split, {what}:")
                    print(f"    full {ms([M(p) for p in F])}   no analogy {ms([M(p) for p in P['noanalogy']])}")
                    paired([M(a) - M(b) for a, b in zip(F, P["noanalogy"])], "    full - no analogy")
            fd = lambda p, c: B(p, c, "food_hungry") - B(p, c, "food_sated")
            rd = lambda p, c: B(p, c, "rest_injured") - B(p, c, "rest_healthy")
            print("P3 dissociation (full): body-state behaviour live vs emotion off vs memory frozen")
            for c in ("live", "zlesion", "tables_frozen", "both_off"):
                print(f"  {c:14s} food hungry-sated {ms([fd(p, c) for p in F])}   rest injured-healthy {ms([rd(p, c) for p in F])}")
            if all("FIRE" in p for p in F):
                print("M6 risk flips with need — fire_cooks: approach to hazard-adjacent food, hungry - full (visit 3):")
                for v, PP in P.items():
                    g = [(p["FIRE"]["live"]["guarded_hungry"] or np.nan) - (p["FIRE"]["live"]["guarded_full"] or np.nan) for p in PP]
                    print(f"  {v:10s} {ms(g)}   level v1->v3 {ms([p['FIRE']['live']['level'][0] for p in PP])}->"
                          f"{ms([p['FIRE']['live']['level'][-1] for p in PP])}")
            if all("TRANSFER" in p for p in F):
                print("U1 transfer (life ratio vs normal world, visit 1 -> 2):")
                for kind in ("recolor", "action_perm", "mirror"):
                    print(f"  {kind:12s} " + " | ".join(
                        f"{c} {ms([p['TRANSFER'][f'{kind}_{c}']['life_ratio1'] for p in F])}->{ms([p['TRANSFER'][f'{kind}_{c}']['life_ratio2'] for p in F])}"
                        for c in ("live", "frozen", "zlesion", "emoff")))
            if all("NEVER_MET" in p for p in F):
                print("U2 a change never met (stable world), sham-corrected recovery; M4 the jump:")
                for v, PP in P.items():
                    rec = [p["NEVER_MET"]["live"]["L_late"] - p["NEVER_MET"]["sham_live"]["L_late"] for p in PP]
                    print(f"  {v:10s} recovery {ms(rec)}")
            if all("ADAPT" in p for p in F):
                print("M3/P4 flip world, hidden inversion, sham-corrected recovery:")
                for v, PP in P.items():
                    A = [p["ADAPT"] for p in PP]
                    print(f"  {v:10s} " + " | ".join(f"{c} {ms([a[c]['L_late'] - a['sham_live']['L_late'] for a in A])}"
                                                      for c in ("live", "live_emoff", "live_zlesion", "frozen")))
                paired([p["ADAPT"]["live"]["L_late"] - p["ADAPT"]["live_emoff"]["L_late"] for p in F], "link on - cut (full)")
            if all(p.get("BELIEF", {}).get("available") for p in F):
                print("U4 hidden-condition belief (corr with the poor-nutrition regime):")
                print("  " + " | ".join(f"{c} {ms([p['BELIEF'][c]['corr_food_belief_vs_poor'] for p in F])}"
                                       for c in ("live", "zlesion", "emoff", "frozen")))


if __name__ == "__main__":
    main()
