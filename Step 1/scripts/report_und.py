"""Verdicts for the understanding batch (math/15). Usage:
    PYTHONPATH=. python scripts/report_und.py results/und [results/pem_ckpt/runs]

  U1 transfer (IDEA §1a)    recolour / relabel / mirror, weights frozen, two visits: life ratio vs the normal world
  U2 never-met change       stable-trained children meet a hidden inversion: recovery vs sham (plain PPO's recurrence
                            never learned this kind of change)
  U3 stuck -> change (§1b)  fire_cooks (food only next to hazards): need-driven risk and survival, emotion off vs on
  U4 hidden belief          the food belief tracks the hidden nutrition regime; does it depend on emotion?
"""
import json, sys
from pathlib import Path
import numpy as np

ARMS = ["pem_plain_stable", "pem_plaingut_stable", "pem_parallel_stable", "pem_parallel_both_stable", "pem_serial_stable",
        "pem_plain_flip", "pem_parallel_flip", "pem_parallel_fixedq_flip"]
LABEL = {"pem_plain_stable": "plain PPO", "pem_plaingut_stable": "plain + memory, direct",
         "pem_parallel_stable": "PARALLEL", "pem_parallel_both_stable": "PARALLEL + sees through memory",
         "pem_serial_stable": "serial", "pem_plain_flip": "plain PPO (flip-trained)",
         "pem_parallel_flip": "PARALLEL (flip-trained)", "pem_parallel_fixedq_flip": "parallel, link off (flip-trained)"}


def per_seed(out_dir, ck_dir, arm):
    """{seed: battery dict}: a trained-here arm's probes file, or a probed checkpoint's _und file"""
    res = {}
    for f in sorted((Path(out_dir) / "runs" / arm).glob("vanilla_seed?_probes.json")):
        res[int(f.name[12])] = json.load(open(f))
    for root in (Path(out_dir) / "probed" / arm, Path(ck_dir) / arm):
        for f in sorted(root.glob("vanilla_seed?_und.json")):
            res.setdefault(int(f.name[12]), json.load(open(f)))
    return res


def ms(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return "   n/a      "
    return f"{x.mean():+.3f}±{x.std(ddof=1) if len(x) > 1 else 0:.3f}"


def paired(x, label):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if x.std(ddof=1) > 0 else float("inf")
    print(f"    {label:70s} {x.mean():+.3f} ± {x.std(ddof=1):.3f}  t({len(x) - 1}) = {t:+.1f}  seeds {np.round(x, 3).tolist()}")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results/und"
    ck = sys.argv[2] if len(sys.argv) > 2 else ("results/pem_ckpt/runs" if Path("results/pem_ckpt/runs").exists()
                                                else "results/pem_remote/pem/runs")
    D = {a: per_seed(out, ck, a) for a in ARMS}
    D = {a: v for a, v in D.items() if v}

    new = "pem_parallel_both_stable"
    lv = lambda d, a: [json.load(open(f))["deployed"]["level"] for f in sorted((Path(d) / a).glob("vanilla_seed?.json"))]
    nb, pl = lv(Path(out) / "runs", new), lv(ck, "pem_plain_stable")
    if nb and pl:
        print(f"LEVEL (deployed): {LABEL[new]} {np.mean(nb):+.4f} (n={len(nb)})  vs plain PPO {np.mean(pl):+.4f} (n={len(pl)})"
              f"  diff {np.mean(nb) - np.mean(pl):+.4f}")

    print("\n=== U1 transfer — same rules, new surface; weights frozen; life ratio vs the normal world, visit 1 -> visit 2 ===")
    for a, S in D.items():
        P = [s["TRANSFER"] for s in S.values() if "TRANSFER" in s]
        if not P:
            continue
        print(f"{LABEL[a]}")
        for kind in ("recolor", "action_perm", "mirror"):
            cells = []
            for c in ("live", "frozen", "zlesion", "emoff"):
                k = f"{kind}_{c}"
                if k in P[0]:
                    cells.append(f"{c} {ms([p[k]['life_ratio1'] for p in P])}->{ms([p[k]['life_ratio2'] for p in P])}")
            print(f"  {kind:12s} " + " | ".join(cells))
        paired([p["recolor_live"]["life_ratio2"] - p["recolor_frozen"]["life_ratio2"] for p in P], "recolour, visit 2: memory live - frozen (re-grounding)")
        paired([p["recolor_live"]["life_ratio2"] - p["recolor_emoff"]["life_ratio2"] for p in P], "recolour, visit 2: link on - cut (doubt helps re-check)")
        paired([p["action_perm_live"]["life_ratio2"] - p["action_perm_frozen"]["life_ratio2"] for p in P], "relabel, visit 2: memory live - frozen")

    print("\n=== U2 a change never met in training — stable-trained, hidden inversion, weights frozen (sham-corrected) ===")
    for a, S in D.items():
        P = [s["NEVER_MET"] for s in S.values() if "NEVER_MET" in s]
        if not P:
            continue
        sh = [p["sham_live"]["L_late"] for p in P]
        row = []
        for c in ("live", "live_emoff", "live_zlesion", "frozen", "poison_live"):
            if c in P[0]:
                row.append(f"{c} {ms([p[c]['L_late'] - s for p, s in zip(P, sh)])}")
        print(f"{LABEL[a]:34s} recovery: " + " | ".join(row))
        print(f"{'':34s} haz step late: live {ms([p['live']['haz_step_late'] for p in P])}  frozen {ms([p['frozen']['haz_step_late'] for p in P])}")
        paired([p["live"]["L_late"] - p["frozen"]["L_late"] for p in P], "recovery: memory live - frozen")
        paired([p["live"]["L_late"] - p["live_emoff"]["L_late"] for p in P], "recovery: link on - cut")

    print("\n=== U3 stuck -> change: fire_cooks (food only next to hazards), weights frozen, 3 visits ===")
    for a, S in D.items():
        P = [s["FIRE"] for s in S.values() if "FIRE" in s]
        if not P:
            continue
        for c in ("live", "zlesion", "frozen"):
            g = [(p[c]["guarded_hungry"] or np.nan) - (p[c]["guarded_full"] or np.nan) for p in P]
            print(f"{(LABEL[a] if c == 'live' else ''):34s} {c:8s} level v1->v3 {ms([p[c]['level'][0] for p in P])}->{ms([p[c]['level'][-1] for p in P])}"
                  f"  life v3 {ms([p[c]['mean_life'][-1] for p in P])}  risk when hungry - full {ms(g)}")
        paired([((p["live"]["guarded_hungry"] or np.nan) - (p["live"]["guarded_full"] or np.nan))
                - ((p["zlesion"]["guarded_hungry"] or np.nan) - (p["zlesion"]["guarded_full"] or np.nan)) for p in P],
               "need-driven risk: live - emotion off")

    print("\n=== U4 the hidden-condition belief (corr of the food belief with the poor-nutrition regime) ===")
    for a, S in D.items():
        P = [s["BELIEF"] for s in S.values() if s.get("BELIEF", {}).get("available")]
        if not P:
            continue
        print(f"{LABEL[a]:34s} " + " | ".join(f"{c} {ms([p[c]['corr_food_belief_vs_poor'] for p in P])}"
                                             for c in ("live", "zlesion", "emoff", "frozen")))
        paired([p["live"]["corr_food_belief_vs_poor"] - p["zlesion"]["corr_food_belief_vs_poor"] for p in P], "belief: live - emotion off")


if __name__ == "__main__":
    main()
