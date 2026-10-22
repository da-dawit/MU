"""Pool development-split results over lives (seeds) and compare two arms goal by goal (ADR-E72, OBS 5.183):
  python scripts/seeds_gate_mw.py --a 'results/mw_seeds/dev/base_s*.txt' --b 'results/mw_seeds/dev/jump_s*.txt' [--gate]

Files pair by their seed suffix (_s0.._s4); within a pair, goals pair by task and goal. Prints each life's two scores,
the pooled difference with a 95% paired bootstrap CI over (life, task, goal) units, and the life-level mean difference
with its range. With --gate, exits 0 only when the pooled CI lies above zero (the gate fixed in advance); with
--margin m as well, when it lies above -m (B no worse than A by more than m: a non-inferiority gate).
"""
import argparse, glob, re, sys

import numpy as np


def load(p):
    d = {}
    for line in open(p):
        m = re.match(r"\s+(\S+)\s+evaluation \d+/\d+; per goal (\d+);", line)
        if m:
            d[m.group(1)] = [int(c) for c in m.group(2)]
    return d


def seed_of(p):
    m = re.search(r"_s(\d+)\.txt$", p)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--margin", type=float, default=0.0)
    a = ap.parse_args()
    A = {seed_of(p): p for p in glob.glob(a.a)}; B = {seed_of(p): p for p in glob.glob(a.b)}
    seeds = sorted(set(A) & set(B))
    if not seeds:
        print("no paired lives"); sys.exit(2)
    xa, xb, life = [], [], []
    for s in seeds:
        da, db = load(A[s]), load(B[s]); ua = ub = 0.0; n = 0
        for t in da:
            if t not in db:
                continue
            for u, v in zip(da[t], db[t]):
                xa.append(u / 3); xb.append(v / 3); ua += u / 3; ub += v / 3; n += 1
        if n:
            life.append((s, ua / n, ub / n))
            print(f"life {s}: A {ua / n:.3f}  B {ub / n:.3f}  ({n} goals)")
    xa, xb = np.array(xa), np.array(xb); d = xb - xa
    rng = np.random.default_rng(0)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    ld = np.array([b - a_ for _, a_, b in life])
    print(f"pooled over {len(seeds)} lives, {len(d)} goals: A {xa.mean():.3f}, B {xb.mean():.3f}; "
          f"difference {d.mean():+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}]; per life {ld.mean():+.3f} "
          f"(min {ld.min():+.3f}, max {ld.max():+.3f}, better in {int((ld > 0).sum())} of {len(ld)})")
    if a.gate:
        sys.exit(0 if lo > -a.margin else 1)


if __name__ == "__main__":
    main()
