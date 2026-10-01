"""MU-Bench verdicts (math/16 §5, M1/M7). Usage: python scripts/report_mubench.py results/und/mubench

Per test stream and agent: eventual success, FIRST-TRY success (no failed real attempt), breaks, attempts, hefts — mean
over seeds with a 95 % bootstrap interval — and paired MU-2 vs each competitor (same objects, same seeds).
"""
import json, sys, glob
import numpy as np


def boot(x, n=2000):
    rng = np.random.default_rng(0); x = np.asarray(x, float)
    s = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(s, 2.5), np.percentile(s, 97.5)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/und/mubench"
    runs = {}
    for f in sorted(glob.glob(f"{root}/mubench_seeds*.json")):
        for agent, lst in json.load(open(f)).items():
            runs.setdefault(agent, []).extend(lst)
    if not runs:
        print("no MU-Bench results"); return
    streams = ["familiar", "lookalike_jars", "novel"]
    for st in streams:
        print(f"\n=== {st} ===   (seeds: {len(next(iter(runs.values())))})")
        print(f"{'agent':12s} {'success':>16s} {'FIRST-TRY':>16s} {'breaks':>7s} {'attempts':>9s} {'hefts':>6s}")
        for a, lst in runs.items():
            s = [x[st]["success"] for x in lst]; ft = [x[st]["first_try_held"] for x in lst]
            lo, hi = boot(s); flo, fhi = boot(ft)
            print(f"{a:12s} {np.mean(s):.2f} [{lo:.2f},{hi:.2f}] {np.mean(ft):.2f} [{flo:.2f},{fhi:.2f}] "
                  f"{np.mean([x[st]['broke'] for x in lst]):7.2f} {np.mean([x[st]['attempts'] for x in lst]):9.2f} "
                  f"{np.mean([x[st]['probes'] for x in lst]):6.2f}")
        if "mu2" in runs:
            for b in runs:
                if b in ("mu2", "oracle"):
                    continue
                d = np.array([x[st]["first_try_held"] for x in runs["mu2"]]) - np.array([y[st]["first_try_held"] for y in runs[b]])
                lo, hi = boot(d)
                print(f"   first-try: MU-2 - {b:10s} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
