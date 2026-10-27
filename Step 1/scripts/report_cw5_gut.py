"""What the gut and the parent buy MU-3 on CausalWorld (cw_gut; run_queue_cw5_gut.sh). Paired by world: every arm of
every life meets the same worlds (the protocols' development worlds, and the lockbox's); every life has its own play,
models and lives.

  python scripts/report_cw5_gut.py [results/cw5_gut/tests] [--tasks pushing,picking]

1. **The arms.** Each arm's mean last fractional success per task over the protocols, pooled over lives (a 95%
   bootstrap interval over the worlds, resampled within each protocol), and per life; how often the gut decided alone.
2. **The comparisons** (pre-registered), B - A per task:
   - what the gut buys: P - P_nogut;
   - what the parent buys: P - S;
   - the taught child against the grown: P - G1;
   with learned grips (stage 2, cw_motor; arms G1L, PL, PL_nogut, SL):
   - what the gut buys: PL - PL_nogut;
   - what the parent buys by showing how: PL - SL;
   - learned against designed grips: PL - P.
   Each pooled over lives, protocols and worlds, with two 95% intervals: a paired bootstrap over the (life, protocol,
   world) units, resampled within each protocol (as seeds_gate_mw does on Meta-World), and a cluster bootstrap that
   resamples lives too. Also per life (better in k of n) and per protocol, with its interval over (life, world).
3. **The lockbox** (touched once) for every arm tested there:
   - the mean per task with its interval, and the IQM over (life, protocol) means (rliable);
   - against the nine published agents (Ahmed et al. 2021, Fig. 10: results/external): the best of nine chosen per
     protocol (an oracle) and the best single agent; the protocols where MU beats the oracle; the space-B protocols
     pooled (P2, P6, P8, P9, P11).
Files: think_<task>_<arm>_s<life>.json and think_<task>_<arm>_s<life>_lockbox.json (cw_think_test5 --gut --tag
_<arm>_s<life>). A missing arm or life is left out, never guessed.
"""
import argparse, csv, glob, json, os, re
import numpy as np

ARMS = ("G1", "P", "P_nogut", "S", "G1L", "PL", "PL_nogut", "SL")      # designed grip; learned grips (cw_motor)
COMPARE = (("P_nogut", "P", "what the gut buys (P - P_nogut)"), ("S", "P", "what the parent buys (P - S)"),
           ("G1", "P", "the taught child against the grown (P - G1)"),
           ("PL_nogut", "PL", "what the gut buys, grips learned (PL - PL_nogut)"),
           ("SL", "PL", "what the parent buys, showing how (PL - SL)"),
           ("P", "PL", "learned against designed grips (PL - P)"))
SPACE_B = ("P2", "P6", "P8", "P9", "P11")                      # code labels: block mass, poses, friction in space B
EXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "external",
                   "causalworld_fig10_bar_values.csv")
rng = np.random.default_rng(0)


def load(d, task, arm, lock=False):
    """{life: {protocol: the worlds' last fractional success}}."""
    pat = re.compile(rf"^think_{task}_{arm}_s(\d+){'_lockbox' if lock else ''}\.json$")
    out = {}
    for f in sorted(glob.glob(os.path.join(d, f"think_{task}_{arm}_s*.json"))):
        m = pat.match(os.path.basename(f))
        if m:
            r = json.load(open(f))
            out[int(m.group(1))] = {p: v for p, v in r.items() if isinstance(v, dict) and "last" in v}
    return out


def boot(units, n=4000, lives=False):
    """units: {(life, protocol): differences over its worlds}. The mean over all units and a 95% interval: worlds
    resampled within each protocol (lives=False), or lives resampled first, then worlds within their protocols."""
    allv = np.concatenate(list(units.values())); L = sorted({l for l, _ in units})
    by_p, by_l = {}, {}
    for (l, p), x in units.items():
        by_p.setdefault(p, []).append(x); by_l.setdefault(l, []).append(x)
    by_p = [np.concatenate(v) for v in by_p.values()]
    stats = np.empty(n)
    for b in range(n):
        if lives:
            xs = [x[rng.integers(0, len(x), len(x))] for l in rng.choice(L, len(L)) for x in by_l[l]]
        else:
            xs = [x[rng.integers(0, len(x), len(x))] for x in by_p]
        stats[b] = np.mean(np.concatenate(xs))
    return float(allv.mean()), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def iqm(x):
    """The interquartile mean (rliable): the mean of the middle half."""
    x = np.sort(np.asarray(x, float)); k = int(0.25 * len(x))
    return float(x[k:len(x) - k].mean()) if len(x) > 2 * k else float(x.mean())


def published():
    if not os.path.exists(EXT):
        return {}
    pub = {}
    for r in csv.DictReader(open(EXT)):
        pub.setdefault(r["task"], {}).setdefault(r["protocol_label_in_paper"], {})[(r["algorithm"], r["curriculum"])] = \
            float(r["mean_last_fractional_success"])
    return pub


def paper_label(task, code):
    i = int(code[1:])
    return f"P{i - 1}" if task == "stacking2" and i >= 4 else code


def arms_table(d, task, lock=False):
    rows = {}
    for arm in ARMS:
        r = load(d, task, arm, lock)
        if not r:
            continue
        units = {(l, p): np.asarray(v["last"], float) for l, ps in r.items() for p, v in ps.items()}
        m, lo, hi = boot(units)
        per = {l: np.mean([np.mean(v["last"]) for v in ps.values()]) for l, ps in r.items()}
        fast = [v.get("fast", 0) / max(v.get("fast", 0) + v.get("slow", 0), 1) for ps in r.values() for v in ps.values()]
        motor = [v["motor_fast"] / max(v.get("fast", 0) + v.get("slow", 0), 1) for ps in r.values() for v in ps.values()
                 if "motor_fast" in v]
        rows[arm] = r
        print(f"   {arm:8s} {m:.3f} [{lo:.3f}, {hi:.3f}] over {len(r)} lives x {len({p for ps in r.values() for p in ps})} "
              f"protocols | per life " + " ".join(f"s{l} {x:.3f}" for l, x in sorted(per.items()))
              + f" | the gut alone {np.mean(fast):.0%} of decisions"
              + (f" (the motor gut {np.mean(motor):.0%})" if motor else ""))
    return rows


def compare(rows, a, b, what):
    A, B = rows.get(a), rows.get(b)
    if not A or not B:
        return
    units = {}
    for l in sorted(set(A) & set(B)):
        for p in sorted(set(A[l]) & set(B[l]), key=lambda p: int(p[1:]) if p[1:].isdigit() else 99):
            x, y = np.asarray(A[l][p]["last"], float), np.asarray(B[l][p]["last"], float); n = min(len(x), len(y))
            units[l, p] = y[:n] - x[:n]
    if not units:
        return
    m, lo, hi = boot(units); _, llo, lhi = boot(units, lives=True)
    lives = sorted({l for l, _ in units}); per = [np.mean(np.concatenate([v for (l2, _), v in units.items() if l2 == l]))
                                                   for l in lives]
    n_w = sum(map(len, units.values()))
    print(f"   {what}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] over {n_w} paired worlds; lives resampled [{llo:+.3f}, "
          f"{lhi:+.3f}]; per life " + " ".join(f"s{l} {x:+.3f}" for l, x in zip(lives, per))
          + f" (better in {sum(x > 0 for x in per)} of {len(per)})")
    ps = sorted({p for _, p in units}, key=lambda p: int(p[1:]) if p[1:].isdigit() else 99)
    line = []
    for p in ps:
        u = {k: v for k, v in units.items() if k[1] == p}; pm, plo, phi = boot(u, n=1000)
        line.append(f"{p} {pm:+.2f} [{plo:+.2f}, {phi:+.2f}]")
    print("     per protocol: " + "  ".join(line))


def lockbox(d, task, pub):
    for arm in ARMS:
        r = load(d, task, arm, lock=True)
        if not r:
            continue
        units = {(l, p): np.asarray(v["last"], float) for l, ps in r.items() for p, v in ps.items()}
        m, lo, hi = boot(units)
        means = {(l, p): float(np.mean(v)) for (l, p), v in units.items()}
        ps = sorted({p for _, p in units}, key=lambda p: int(p[1:]) if p[1:].isdigit() else 99)
        mu = {p: float(np.mean([v for (l, q), v in means.items() if q == p])) for p in ps}
        n_w = sum(map(len, units.values())) // max(len(ps), 1) // max(len(r), 1)
        line = (f"   {arm:8s} {m:.3f} [{lo:.3f}, {hi:.3f}], IQM {iqm(list(means.values())):.3f} over {len(r)} lives x "
                f"{len(ps)} protocols x {n_w} worlds")
        if task in pub:
            lab = {p: paper_label(task, p) for p in ps}
            best9 = {p: max(pub[task][lab[p]].values()) for p in ps if lab[p] in pub[task]}
            agents = list(next(iter(pub[task].values())).keys())
            single = max(agents, key=lambda a_: np.mean([pub[task][lab[p]][a_] for p in best9]))
            s_mean = np.mean([pub[task][lab[p]][single] for p in best9])
            sb = [p for p in SPACE_B if p in best9]
            line += (f" | best of 9 (oracle) {np.mean(list(best9.values())):.3f}, best agent {single[0]}({single[1]}) "
                     f"{s_mean:.3f}; MU above the oracle on {sum(mu[p] > best9[p] for p in best9)} of {len(best9)}")
            if sb:
                line += (f"; space B ({', '.join(sb)}): MU {np.mean([mu[p] for p in sb]):.3f} vs oracle "
                         f"{np.mean([best9[p] for p in sb]):.3f}")
            print(line)
            print("     per protocol (MU / best of 9): " + "  ".join(f"{p} {mu[p]:.2f}/{best9[p]:.2f}" for p in best9))
        else:
            print(line + " (no published agents)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="results/cw5_gut/tests")
    ap.add_argument("--tasks", default="pushing,picking,pick_and_place,stacking2")
    a = ap.parse_args()
    pub = published()
    if not pub:
        print(f"(no published values at {EXT}: the lockbox is reported without them)")
    for task in a.tasks.split(","):
        if not any(load(a.dir, task, arm) or load(a.dir, task, arm, True) for arm in ARMS):
            continue
        print(f"== {task}: the development worlds")
        rows = arms_table(a.dir, task)
        for x, y, what in COMPARE:
            compare(rows, x, y, what)
        if any(load(a.dir, task, arm, True) for arm in ARMS):
            print(f"== {task}: the lockbox (touched once)")
            lockbox(a.dir, task, pub)


if __name__ == "__main__":
    main()
