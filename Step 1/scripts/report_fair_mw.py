"""The fair comparison on ML45 (OBS 5.215, pre-registered): MU against the published meta-RL baselines, every goal's
three evaluation episodes counted, both with MU's repeat. MU is Dawit Chun's idea.
  python scripts/report_fair_mw.py --mu 'results/box_mw/box4/ml45/PJ45R_s*.txt' \
      --mu-own 'results/box_mw/box4/ml45/PJ45R_own_s*.txt' \
      --base maml_trpo='results/box_mw/baselines_fair_maml/fair_maml_trpo_s*.jsonl' --base rl2='...'

For each baseline (its seeds pooled; each seed's better evaluation by (b), as fixed in OBS 5.215):
  (a) per goal, the agent's own policy; (b) with the repeat; (c) Meta-World's own count; (d) the share of goals that
  met success in adaptation (scripts/baseline_fair_eval.py logs them).
MU: per goal, with the repeat (--mu) and its own way (--mu-own, the same adaptation), and the goals where an adaptation
episode met success (each goal's belief records "adaptation episodes met success"; MU never sees it).
Gate 1: MU with the repeat above the baseline's (b), the difference's 95% CI above zero: a bootstrap over goals within
lives (MU) and within seeds (the baseline), each resampled at its own size.
Gate 2: MU met success in adaptation in a larger share of goals than the baseline (d).
"""
import argparse, ast, glob, json, re, sys
from collections import defaultdict

import numpy as np


def load_mu(p):
    """task -> [(successes of 3, met in adaptation)] per goal."""
    d = {}
    for line in open(p):
        m = re.match(r"\s+(\S+)\s+evaluation \d+/\d+; per goal (\d+); believed \([^)]*\): (\[.*\])\s*$", line)
        if m:
            beliefs = ast.literal_eval(m.group(3))
            d[m.group(1)] = [(int(c), b[4] > 0) for c, b in zip(m.group(2), beliefs)]
    return d


def load_base(p):
    """eval index -> dict(goals=[(task, own, repeat, met)], original=[per iteration])."""
    ev = defaultdict(lambda: dict(goals=[], original=[]))
    for line in open(p):
        r = json.loads(line)
        if "goals" not in r:
            continue
        e = ev[r["eval"]]
        for g in r["goals"]:
            e["goals"].append((g["task"], float(np.mean(g["own"])), float(np.mean(g["repeat"])), bool(g["met"])))
        e["original"].append(float(np.mean(list(r["original_count"].values()))))
    return ev


def seed_of(p):
    m = re.search(r"_s(\d+)\.(txt|jsonl)$", p)
    return int(m.group(1)) if m else None


def boot_diff(groups_a, groups_b, n=10000, seed=0):
    """95% CI of mean(B) - mean(A), goals resampled within each group (a life or a seed)."""
    rng = np.random.default_rng(seed)
    ga = [np.asarray(g, float) for g in groups_a if len(g)]; gb = [np.asarray(g, float) for g in groups_b if len(g)]
    out = np.empty(n)
    for k in range(n):
        a = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in ga])
        b = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in gb])
        out[k] = b.mean() - a.mean()
    return np.percentile(out, 2.5), np.percentile(out, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mu", required=True, help="MU's test files with the repeat (glob)")
    ap.add_argument("--mu-own", default=None, help="the same tests, MU's own way (glob)")
    ap.add_argument("--base", action="append", default=[], help="name=glob of a baseline's fair_*.jsonl")
    a = ap.parse_args()

    mu = {seed_of(p): load_mu(p) for p in sorted(glob.glob(a.mu))}
    mu = {s: d for s, d in mu.items() if d}
    if not mu:
        print("no MU files"); sys.exit(2)
    mu_rep = [[c / 3 for t in sorted(d) for c, _ in d[t]] for d in mu.values()]
    mu_met = [[float(m) for t in sorted(d) for _, m in d[t]] for d in mu.values()]
    mu_task = defaultdict(list); mu_task_met = defaultdict(list)
    for d in mu.values():
        for t, gs in d.items():
            mu_task[t] += [c / 3 for c, _ in gs]; mu_task_met[t] += [float(m) for _, m in gs]
    line = f"MU, {len(mu)} lives, {sum(map(len, mu_rep))} goals: with the repeat {np.mean(np.concatenate(mu_rep)):.3f}"
    mu_own = None
    if a.mu_own:
        o = {seed_of(p): load_mu(p) for p in sorted(glob.glob(a.mu_own))}
        mu_own = [[c / 3 for t in sorted(d) for c, _ in d[t]] for d in o.values() if d]
        line += f"; own way {np.mean(np.concatenate(mu_own)):.3f}"
    print(line + f"; met success in adaptation {np.mean(np.concatenate(mu_met)):.3f} of goals")

    tasks = sorted(mu_task)
    table = {"MU": {t: (np.mean(mu_task[t]), np.mean(mu_task_met[t])) for t in tasks}}
    for spec in a.base:
        name, pat = spec.split("=", 1)
        own, rep, met, orig, used = [], [], [], [], []
        by_task = defaultdict(lambda: ([], []))
        for p in sorted(glob.glob(pat)):
            ev = load_base(p)
            if not ev:
                continue
            k = max(ev, key=lambda e: (np.mean([g[2] for g in ev[e]["goals"]]), e))   # its better evaluation, by (b)
            gs = ev[k]["goals"]
            own.append([g[1] for g in gs]); rep.append([g[2] for g in gs]); met.append([float(g[3]) for g in gs])
            orig.append(np.mean(ev[k]["original"])); used.append(f"s{seed_of(p)}:eval{k}({len(ev)})")
            for t, _, r, m in gs:
                by_task[t][0].append(r); by_task[t][1].append(float(m))
        if not rep:
            print(f"{name}: no evaluations yet"); continue
        R = np.concatenate(rep)
        print(f"\n{name}, {len(rep)} seeds ({' '.join(used)}), {len(R)} goals:")
        print(f"  (a) per goal, own policy  {np.mean(np.concatenate(own)):.3f}   "
              f"(per seed {' '.join(f'{np.mean(x):.3f}' for x in own)})")
        print(f"  (b) with the repeat       {R.mean():.3f}   (per seed {' '.join(f'{np.mean(x):.3f}' for x in rep)})")
        print(f"  (c) Meta-World's count    {np.mean(orig):.3f}   (per seed {' '.join(f'{x:.3f}' for x in orig)})")
        print(f"  (d) met in adaptation     {np.mean(np.concatenate(met)):.3f}")
        lo, hi = boot_diff(rep, mu_rep)
        dm = np.mean(np.concatenate(mu_rep)) - R.mean()
        g1 = lo > 0; g2 = np.mean(np.concatenate(mu_met)) > np.mean(np.concatenate(met))
        print(f"  gate 1: MU {np.mean(np.concatenate(mu_rep)):.3f} - {name} {R.mean():.3f} = {dm:+.3f}, "
              f"95% CI [{lo:+.3f}, {hi:+.3f}]: {'holds' if g1 else 'fails'}")
        print(f"  gate 2: met in adaptation, MU {np.mean(np.concatenate(mu_met)):.3f} vs {name} "
              f"{np.mean(np.concatenate(met)):.3f}: {'holds' if g2 else 'fails'}")
        if mu_own is not None:
            lo2, hi2 = boot_diff(own, mu_own)
            print(f"  each its own way: MU {np.mean(np.concatenate(mu_own)):.3f} - {name} "
                  f"{np.mean(np.concatenate(own)):.3f}, 95% CI [{lo2:+.3f}, {hi2:+.3f}]")
        table[name] = {t: (np.mean(by_task[t][0]), np.mean(by_task[t][1])) for t in tasks if by_task[t][0]}

    print("\nper task, with the repeat (met in adaptation):")
    print(f"  {'task':18s}" + "".join(f"{n:>16s}" for n in table))
    for t in tasks:
        print(f"  {t:18s}" + "".join(f"{table[n][t][0]:10.2f} ({table[n][t][1]:.2f})" if t in table[n] else f"{'-':>16s}"
                                     for n in table))


if __name__ == "__main__":
    main()
