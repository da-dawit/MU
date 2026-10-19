"""MU-3 against CausalWorld's published agents, protocol by protocol (OBS 5.155).

  python scripts/report_think5.py [results/box_cw/cw_think5] [_full7]

For each task: MU-3's mean last fractional success per protocol (20 worlds; a bootstrap 95% interval over all its
worlds), the published best of the nine agents chosen separately for each protocol (an oracle), and the best single
published agent (PPO, SAC or TD3 with one of three curricula; the one with the highest mean over protocols). Published
values: Ahmed et al. (ICLR 2021), read from the vector data of Fig. 10 (results/external). stacking2 has no code P3;
its code P4-P11 are the paper's P3-P10.
"""
import csv, json, os, sys
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "results/box_cw/cw_think5"
tag = sys.argv[2] if len(sys.argv) > 2 else "_full7"
ext = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "external", "causalworld_fig10_bar_values.csv")
pub = {}
for r in csv.DictReader(open(ext)):
    pub.setdefault(r["task"], {}).setdefault(r["protocol_label_in_paper"], {})[(r["algorithm"], r["curriculum"])] = \
        float(r["mean_last_fractional_success"])


def paper_label(task, code):
    i = int(code[1:])
    return f"P{i - 1}" if task == "stacking2" and i >= 4 else code


rng = np.random.default_rng(0)
print(f"{'task':15s} {'MU-3':>7s} {'95% CI':>15s} {'best of 9':>10s} {'best agent':>22s} {'protocols MU-3 > best of 9':>28s}")
for task in ("pushing", "picking", "pick_and_place", "stacking2", "towers"):
    f = os.path.join(d, f"think_{task}{tag}.json")
    if not os.path.exists(f):
        continue
    r = json.load(open(f)); ps = [p for p in r if p.startswith("P") or p.startswith("D")]
    mu = {p: float(np.mean(r[p]["last"])) for p in ps}
    allw = np.array([r[p]["last"] for p in ps])                                  # (protocols, worlds)
    boot = [np.mean([np.mean(row[rng.integers(0, len(row), len(row))]) for row in allw]) for _ in range(4000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    line = f"{task:15s} {np.mean(list(mu.values())):7.3f} [{lo:.3f}, {hi:.3f}]"
    if task in pub:
        labels = {p: paper_label(task, p) for p in ps}
        best9 = {p: max(pub[task][labels[p]].values()) for p in ps if labels[p] in pub[task]}
        agents = list(next(iter(pub[task].values())).keys())
        single = max(agents, key=lambda a: np.mean([pub[task][labels[p]][a] for p in ps if labels[p] in pub[task]]))
        s_mean = np.mean([pub[task][labels[p]][single] for p in ps if labels[p] in pub[task]])
        wins = sum(mu[p] > best9[p] for p in best9)
        line += f" {np.mean(list(best9.values())):10.3f} {single[0]}({single[1]}) {s_mean:.3f} {wins:>14d} of {len(best9)}"
        print(line)
        print("   per protocol (MU-3 / best of 9): " + "  ".join(f"{p} {mu[p]:.2f}/{best9[p]:.2f}" for p in best9))
    else:
        print(line + "   (no published agents)")
        print("   per world: " + "  ".join(f"{p} {mu[p]:.2f}" for p in ps))
