"""Two development-split results from dev_eval_mw.py, compared goal by goal (OBS 5.170):
  ~/.venvs/igen_mw/bin/python scripts/compare_dev_mw.py results/mw_mind/dev10_base.txt results/mw_mind/dev10_level.txt

Within a goal the three evaluation episodes nearly always agree, so the unit is the goal. Prints the difference of the
mean success with a paired bootstrap 95% interval (goals resampled within each task), the fresh goals (4-9) apart from
those looked at during development (0-3), and the IQM over (task, goal) runs with bootstrap intervals (Agarwal et al.
2021, as Meta-World+ reports).
"""
import re, sys

import numpy as np
def load(p):
    d = {}
    for line in open(p):
        m = re.match(r"\s+(\S+)\s+evaluation \d+/\d+; per goal (\d+);", line)
        if m: d[m.group(1)] = np.array([int(c) for c in m.group(2)])
    return d
b, l = load(sys.argv[1]), load(sys.argv[2])
tasks = sorted(b); B = np.stack([b[t] for t in tasks]) / 3; L = np.stack([l[t] for t in tasks]) / 3   # (task, goal)
T = np.arange(len(tasks))[:, None]; rng = np.random.default_rng(0); diffs = []
for _ in range(20000):                       # resample goals within each task (paired), mean over tasks
    j = rng.integers(0, B.shape[1], size=B.shape); diffs.append((L[T, j] - B[T, j]).mean())
diffs = np.array(diffs)
print(f"all goals: A {B.mean():.3f}, B {L.mean():.3f}; difference {L.mean() - B.mean():+.3f}, 95% CI [{np.percentile(diffs, 2.5):+.3f}, {np.percentile(diffs, 97.5):+.3f}]")
print(f"goals 4-9 (fresh): A {B[:, 4:].mean():.3f}, B {L[:, 4:].mean():.3f}; goals 0-3: A {B[:, :4].mean():.3f}, B {L[:, :4].mean():.3f}")
def iqm(x):
    x = np.sort(np.ravel(x)); n = len(x); return x[int(np.floor(n * 0.25)):int(np.ceil(n * 0.75))].mean()
bi = [iqm(B[T, rng.integers(0, B.shape[1], B.shape)]) for _ in range(5000)]
li = [iqm(L[T, rng.integers(0, L.shape[1], L.shape)]) for _ in range(5000)]
print(f"IQM over (task, goal) runs: A {iqm(B):.3f} [{np.percentile(bi, 2.5):.3f}, {np.percentile(bi, 97.5):.3f}], B {iqm(L):.3f} [{np.percentile(li, 2.5):.3f}, {np.percentile(li, 97.5):.3f}]")
