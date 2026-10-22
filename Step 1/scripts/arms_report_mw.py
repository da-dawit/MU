"""Any battery's report: each arm against its reference, over lives (OBS 5.189-5.190):
  python scripts/arms_report_mw.py <dir> "B:base=results/box_mw/mw_seeds/dev/base" "C:B" "D:B" "D_lesion:D" ...

Each pair is ARM:REF; an arm or reference is a name under <dir> (files NAME_s<life>.txt), or NAME=PATH_PREFIX for one
elsewhere (files PATH_PREFIX_s<life>.txt). For each pair: the arm's mean over lives and each life's score, the
reference's, and the paired difference pooled over (life, task, goal) with a 95% bootstrap CI, and in how many lives
the arm was better. Then each arm per task (evaluation episodes over lives).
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


def lives(prefix):
    out = {}
    for p in glob.glob(prefix + "_s*.txt"):
        m = re.fullmatch(re.escape(prefix) + r"_s(\d+)\.txt", p)
        if m:
            d = load(p)
            if d:
                out[int(m.group(1))] = d
    return out


def score(d):
    v = [x / 3 for t in d for x in d[t]]
    return float(np.mean(v)) if v else float("nan")


def compare(A, B):
    """B - A, paired by life, task and goal."""
    xa, xb, per = [], [], []
    for s in sorted(set(A) & set(B)):
        ua, ub = [], []
        for t in A[s]:
            if t in B[s]:
                for u, v in zip(A[s][t], B[s][t]):
                    ua.append(u / 3); ub.append(v / 3)
        if ua:
            xa += ua; xb += ub; per.append(np.mean(ub) - np.mean(ua))
    if not xa:
        return None
    d = np.array(xb) - np.array(xa); rng = np.random.default_rng(0)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), int((np.array(per) > 0).sum()), len(per)


def main():
    root, pairs = sys.argv[1], sys.argv[2:]
    named = {}

    def get(spec):
        name, _, path = spec.partition("=")
        if name not in named:
            named[name] = lives(path if path else os.path.join(root, name))
        return name, named[name]
    rows = []
    for pair in pairs:
        a, _, r = pair.partition(":")
        an, A = get(a); rn, R = get(r)
        if not A or not R:
            print(f"{an} vs {rn}: missing ({len(A)} and {len(R)} lives)"); continue
        c = compare(R, A)
        la = " ".join(f"{score(A[s]):.3f}" for s in sorted(A))
        print(f"{an:12s} {np.mean([score(A[s]) for s in A]):.3f} (lives {la})  vs {rn:10s} "
              f"{np.mean([score(R[s]) for s in R]):.3f}:  "
              + (f"{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}], better in {c[3]} of {c[4]} lives" if c else "no pairs"))
        rows.append(an)
    tasks = sorted({t for n in named.values() for s in n.values() for t in s})
    if tasks:
        print("\nper task (evaluation episodes over lives):")
        print(" " * 22 + "".join(f"{n[:10]:>11s}" for n in named))
        for t in tasks:
            cells = []
            for n in named.values():
                tot = sum(sum(s[t]) for s in n.values() if t in s); den = sum(3 * len(s[t]) for s in n.values() if t in s)
                cells.append(f"{tot:>5d}/{den:<5d}" if den else " " * 11)
            print(f"{t:22s}" + "".join(cells))


if __name__ == "__main__":
    main()
