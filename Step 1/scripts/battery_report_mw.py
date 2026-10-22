"""The seeds battery's report (OBS 5.183-5.184): every arm against its reference, over five lives:
  python scripts/battery_report_mw.py [results/box_mw/mw_seeds]

For each arm: the mean over lives, each life's score, and the paired difference against its reference (base for the
lesions, the jump and the test-time switches; the child alone for the parent arms; the jump for the jump without its
memory), pooled over (life, task, goal) with a 95% bootstrap CI, and in how many lives it was better. Then per task,
and ML45's test tasks by life.
"""
import glob, os, re, sys

import numpy as np


def load(p):
    d = {}
    for line in open(p):
        m = re.match(r"\s+(\S+)\s+evaluation \d+/\d+; per goal (\d+);", line)
        if m:
            d[m.group(1)] = [int(c) for c in m.group(2)]
    return d


def lives(root, arm):
    out = {}
    for p in glob.glob(os.path.join(root, f"{arm}_s*.txt")):
        m = re.search(r"_s(\d+)\.txt$", p)
        if m and re.fullmatch(rf"{re.escape(arm)}_s\d+\.txt", os.path.basename(p)):
            d = load(p)
            if d:
                out[int(m.group(1))] = d
    return out


def mean(d):
    v = [x / 3 for t in d for x in d[t]]
    return float(np.mean(v)) if v else float("nan")


def paired(A, B, rng):
    a, b, per = [], [], []
    for s in sorted(set(A) & set(B)):
        ua, ub = [], []
        for t in A[s]:
            if t in B[s]:
                for x, y in zip(A[s][t], B[s][t]):
                    ua.append(x / 3); ub.append(y / 3)
        a += ua; b += ub; per.append(np.mean(ub) - np.mean(ua))
    if not a:
        return None
    d = np.array(b) - np.array(a)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), sum(x > 0 for x in per), len(per)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/box_mw/mw_seeds"
    rng = np.random.default_rng(0)
    dev = os.path.join(root, "dev")
    arms = [("base", None), ("jump", "base"), ("jump_nomem", "jump"), ("insight_off", "base"), ("doubt_off", "base"),
            ("gut", "base"), ("analogy", "base"), ("noplay", "base"), ("nopractice", "base"),
            ("child", None), ("child_show", "child"), ("child_full", "child")]
    L = {a: lives(dev, a) for a, _ in arms}
    print(f"{'arm':12s} {'lives':>5s} {'mean':>6s}  per life                         vs      difference [95% CI]       better in")
    for a, ref in arms:
        if not L[a]:
            print(f"{a:12s}   (no results)"); continue
        per = " ".join(f"{mean(L[a][s]):.3f}" for s in sorted(L[a]))
        line = f"{a:12s} {len(L[a]):5d} {np.mean([mean(L[a][s]) for s in L[a]]):6.3f}  {per:32s}"
        if ref and L[ref]:
            got = paired(L[ref], L[a], rng)
            if got:
                m, lo, hi, k, n = got
                line += f" {ref:7s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]   {k} of {n}"
        print(line)
    print("\nper task (mean over lives, of 1):")
    tasks = sorted({t for s in L["base"] for t in L["base"][s]}) if L["base"] else []
    for t in tasks:
        row = []
        for a, _ in arms:
            v = [np.mean(L[a][s][t]) / 3 for s in L[a] if t in L[a][s]]
            row.append(f"{a}={np.mean(v):.2f}" if v else f"{a}=-")
        print(f"  {t:24s} " + " ".join(row))
    jl = []                                              # the jumps of the jump arm's lives (F5)
    for p in glob.glob(os.path.join(dev, "jump_s*.txt")):
        for line in open(p):
            m = re.match(r"\s+(\S+)\s+evaluation \d+/\d+; per goal (\d+); believed \([^)]*\): (.*)$", line)
            if not m:
                continue
            import ast
            for g, x in enumerate(ast.literal_eval(m.group(3))):
                if len(x) > 6:
                    jl.append((m.group(1), int(m.group(2)[g]), x[6]))
    if jl:
        frames = {}
        for _, _, js in jl:
            for e, f, v in js:
                frames.setdefault(f, []).append(v if v is not None else float("nan"))
        n_goals = len(jl); n_j = sum(1 for _, _, js in jl if js)
        print(f"\njumps (jump arm): {n_j} of {n_goals} goals jumped; by frame (count, mean value, share that met "
              f"success in their episode):")
        for f, vs in sorted(frames.items(), key=lambda t: -len(t[1])):
            v = np.array(vs, float)
            print(f"  {f:9s} {len(v):4d}  {np.nanmean(v):+.2f}  {np.mean(v >= 0.999):.2f}")
        sud = [(t, ev) for t, ev, js in jl if any(v is not None and v >= 0.999 for _, _, v in js)]
        print(f"  goals where a jump's own episode met success (F5's sudden success): {len(sud)}; their evaluation "
              f"{sum(ev for _, ev in sud)}/{3 * len(sud)}")
    ml = os.path.join(root, "ml45")
    M = {a: lives(ml, a) for a in ("mu", "insight_off", "jump_off")}
    if M["mu"]:
        print("\nML45 test tasks (10 goals each), by life:")
        for a in M:
            if M[a]:
                print(f"  {a:12s} " + " ".join(f"s{s} {mean(M[a][s]):.3f}" for s in sorted(M[a])) +
                      f"   mean {np.mean([mean(M[a][s]) for s in M[a]]):.3f}")
        for a in ("insight_off", "jump_off"):
            if M[a]:
                got = paired(M[a], M["mu"], rng)
                if got:
                    m, lo, hi, k, n = got
                    print(f"  MU vs {a}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}], better in {k} of {n} lives")
        for t in sorted({t for s in M["mu"] for t in M["mu"][s]}):
            print(f"  {t:24s} " + " ".join(f"s{s} {sum(M['mu'][s][t])}/{3 * len(M['mu'][s][t])}" for s in sorted(M["mu"])))


if __name__ == "__main__":
    main()
