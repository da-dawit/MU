"""Two CausalWorld arms on the development worlds, paired by world (any arms, any directories):

  python scripts/report_pair.py results/box_e/cw5_ease_e/tests:PEE results/box_e/cw5_lend/tests:PLF [--tasks picking,pushing]

Per task: each arm's mean last fractional success (95% CI over worlds) and per life; then B - A paired by (life,
protocol, world), with lives resampled too, per life (better in k of n), and per protocol (report_cw5_gut.compare).
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_cw5_gut import load, boot, compare          # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tasks = "picking,pushing"
    for i, a in enumerate(sys.argv):
        if a == "--tasks" and i + 1 < len(sys.argv):
            tasks = sys.argv[i + 1]
    (da, ta), (db, tb) = (x.rsplit(":", 1) for x in args[:2])
    for task in tasks.split(","):
        print(f"\n{task}: development worlds (mean last fractional success, 95% CI over worlds)")
        rows = {}
        for d, t in ((da, ta), (db, tb)):
            r = load(d, task, t)
            if not r:
                print(f"   {t}: (no tests in {d})"); continue
            units = {(l, p): np.asarray(v["last"], float) for l, ps in r.items() for p, v in ps.items()}
            m, lo, hi = boot(units)
            per = {l: np.mean([np.mean(v["last"]) for v in ps.values()]) for l, ps in r.items()}
            print(f"   {t:6s} {m:.3f} [{lo:.3f}, {hi:.3f}] | per life " + "  ".join(f"s{l} {x:.3f}" for l, x in sorted(per.items())))
            rows[t] = r
        compare(rows, ta, tb, f"{tb} - {ta}")


if __name__ == "__main__":
    main()
