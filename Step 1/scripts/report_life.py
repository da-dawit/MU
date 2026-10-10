"""Verdicts J1-J4 for one MU's life in pushing and picking (OBS 5.109), against CausalWorld's published agents.

  python scripts/report_life.py [--life results/box_cw/cw_life] [--out results/box_cw/cw_life/report.txt]

Published agents: PPO / SAC / TD3 x curricula 0-2, read from the CausalWorld paper's Fig. 10 (results/external).
"best" is the best of the nine per protocol (an oracle choice, not one agent); "generalist" is the single agent with
the best mean over P0-P11.
"""
from __future__ import annotations

import argparse, collections, csv, json, os
import numpy as np

PROTOCOLS = [f"P{i}" for i in range(12)]
SPACE_B = ["P6", "P8", "P9", "P11"]
EXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "external", "causalworld_fig10_bar_values.csv")


def boot_ci(d, n=4000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def published(task):
    agents = collections.defaultdict(dict)
    for r in csv.DictReader(open(EXT)):
        if r["task"] == task:
            agents[f"{r['algorithm']}({r['curriculum']})"][r["protocol_label_in_paper"]] = float(r["mean_last_fractional_success"])
    best = {p: max(v[p] for v in agents.values()) for p in PROTOCOLS}
    gen = max(agents, key=lambda k: np.mean([agents[k][p] for p in PROTOCOLS]))
    return best, gen, agents[gen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--life", default="results/box_cw/cw_life")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = []
    say = lambda s="": (print(s), out.append(s))
    mu, tab = {}, {}
    for t in ("pushing", "picking"):
        f = os.path.join(a.life, f"protocols_{t}.json")
        if not os.path.exists(f):
            say(f"{t}: no protocols_{t}.json yet"); continue
        res = json.load(open(f))["MU"]
        mu[t] = {p: np.asarray(res[p]["last"]) for p in PROTOCOLS if p in res}
        best, gen, genv = published(t)
        say(f"== {t}: mean last fractional success (100 episodes per protocol; seeds 10,000*i + j) ==")
        say("agent".ljust(16) + " ".join(p.rjust(5) for p in PROTOCOLS) + "   mean  space-B")
        rows = [("MU", {p: float(v.mean()) for p, v in mu[t].items()}), ("best of 9", best), (gen, genv)]
        for name, v in rows:
            vals = [v.get(p) for p in PROTOCOLS]
            have = [x for x in vals if x is not None]
            sb = [v[p] for p in SPACE_B if p in v]
            say(name.ljust(16) + " ".join("    -" if x is None else f"{x:5.2f}" for x in vals)
                + f"  {np.mean(have):5.3f}" + (f"  {np.mean(sb):5.3f}" if len(sb) == 4 else ""))
        wins = [p for p in mu[t] if mu[t][p].mean() >= best[p]]
        say(f"MU >= best published on {len(wins)}/{len(mu[t])}: {', '.join(wins)}")
        if len(mu[t]) == 12:
            m, lo, hi = boot_ci(np.concatenate([mu[t][p] for p in PROTOCOLS]))
            say(f"MU mean {m:.3f} [95% CI {lo:.3f}, {hi:.3f}]; generalist {gen} {np.mean(list(genv.values())):.3f}; "
                f"best-of-9 oracle {np.mean(list(best.values())):.3f}")
        tab[t] = (best, gen, genv)
        say()
    say("== Verdicts (registered in OBS 5.109 before the run) ==")
    if "pushing" in mu and len(mu["pushing"]) == 12:
        pm = float(np.mean([mu["pushing"][p].mean() for p in PROTOCOLS]))
        pb = float(np.mean([mu["pushing"][p].mean() for p in SPACE_B]))
        say(f"J1 pushing mean >= 0.85: {pm:.3f}  => {'PASS' if pm >= 0.85 else 'FAIL'}")
        say(f"J2 pushing space-B mean >= 0.70: {pb:.3f}  => {'PASS' if pb >= 0.70 else 'FAIL'}")
        say(f"J4 pushing mean >= 0.804 - 0.02: {pm:.3f}  => {'PASS' if pm >= 0.784 else 'FAIL'}")
    if "picking" in mu and len(mu["picking"]) == 12:
        km = float(np.mean([mu["picking"][p].mean() for p in PROTOCOLS])); best = tab["picking"][0]
        beat = [p for p in SPACE_B if mu["picking"][p].mean() >= best[p]]
        ok = km >= 0.30 and len(beat) >= 3
        say(f"J3 picking mean >= 0.30 ({km:.3f}) and >= best published on 3 of P6/P8/P9/P11 "
            f"({len(beat)}: {', '.join(beat) or 'none'})  => {'PASS' if ok else 'FAIL'}")
    if a.out:
        open(a.out, "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
