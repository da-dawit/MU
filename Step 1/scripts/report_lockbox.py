"""A declared CausalWorld lockbox measurement against the published agents, for any arms (OBS 5.242, 5.244, 5.246):

  python scripts/report_lockbox.py results/box_d/cw5_lock_reflex_nudge/tests:PRNL results/box_d/cw5_lock_nudge2/tests:PNL2

Per arm (directory:tag; its think_<task>_<tag>_s<life>_lockbox.json files), per task: the mean last fractional
success with a 95% bootstrap interval over the worlds (resampled within each protocol), the IQM over (life,
protocol) means (rliable), and the nine published agents (Ahmed et al. 2021, Fig. 10): the best of nine per protocol
(an oracle), the best single agent and the protocols where the arm is above the oracle. For each pair of arms after
the first, the paired difference against the first (by life, protocol and world), with lives resampled too.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_cw5_gut import load, boot, iqm, published, paper_label      # noqa: E402


def main():
    arms = [a.rsplit(":", 1) for a in sys.argv[1:] if not a.startswith("--")]
    pub = published()
    for task in ("pushing", "picking"):
        print(f"\n== {task}, the lockbox")
        rows = {}
        for d, tag in arms:
            r = load(d, task, tag, lock=True)
            if not r:
                print(f"   {tag}: (no lockbox tests in {d})"); continue
            rows[tag] = r
            units = {(l, p): np.asarray(v["last"], float) for l, ps in r.items() for p, v in ps.items()}
            m, lo, hi = boot(units)
            means = {k: float(np.mean(v)) for k, v in units.items()}
            ps = sorted({p for _, p in units}, key=lambda p: int(p[1:]))
            mu = {p: float(np.mean([v for (l, q), v in means.items() if q == p])) for p in ps}
            n_w = sum(map(len, units.values())) // max(len(ps), 1) // max(len(r), 1)
            line = f"   {tag:6s} {m:.3f} [{lo:.3f}, {hi:.3f}], IQM {iqm(list(means.values())):.3f} ({len(r)} lives x {len(ps)} protocols x {n_w} worlds)"
            if task in pub:
                lab = {p: paper_label(task, p) for p in ps}
                best9 = {p: max(pub[task][lab[p]].values()) for p in ps if lab[p] in pub[task]}
                agents = list(next(iter(pub[task].values())).keys())
                single = max(agents, key=lambda a_: np.mean([pub[task][lab[p]][a_] for p in best9]))
                s_mean = np.mean([pub[task][lab[p]][single] for p in best9])
                line += (f" | oracle {np.mean(list(best9.values())):.3f}, best agent {single[0]}({single[1]}) {s_mean:.3f}; "
                         f"above the oracle on {sum(mu[p] > best9[p] for p in best9)} of {len(best9)}; "
                         f"CI {'above' if lo > s_mean else ('below' if hi < s_mean else 'around')} the best agent")
                print(line)
                print("     per protocol (arm / oracle / best agent): " + "  ".join(
                    f"{p} {mu[p]:.2f}/{best9[p]:.2f}/{pub[task][lab[p]][single]:.2f}" for p in best9))
            else:
                print(line)
        tags = list(rows)
        for b in tags[1:]:
            A, B = rows[tags[0]], rows[b]; units = {}
            for l in sorted(set(A) & set(B)):
                for p in set(A[l]) & set(B[l]):
                    x, y = np.asarray(A[l][p]["last"], float), np.asarray(B[l][p]["last"], float); n = min(len(x), len(y))
                    units[l, p] = y[:n] - x[:n]
            if not units:
                continue
            m, lo, hi = boot(units); _, llo, lhi = boot(units, lives=True)
            lives = sorted({l for l, _ in units})
            per = [np.mean(np.concatenate([v for (l2, _), v in units.items() if l2 == l])) for l in lives]
            print(f"   {b} - {tags[0]}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (lives resampled [{llo:+.3f}, {lhi:+.3f}]); "
                  f"better in {sum(x > 0 for x in per)} of {len(per)} lives")


if __name__ == "__main__":
    main()
