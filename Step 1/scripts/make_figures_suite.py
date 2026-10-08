"""The MU-Bench suite figures (OBS 5.66) -> igen_emergent/figures/suite/

  python "Step 1/scripts/make_figures_suite.py" ["Step 1/results/suite_remote/suite"]

suite_learning      one panel per task (as in the TD3 paper): score per object along the same 3,000-object stream,
                    every agent learning as it goes (rolling 100), mean +- s.e. over seeds
suite_eval          one panel per task: the standard RL evaluation curve (frozen copies after n objects, fixed set)
suite_auc_breaks    per task: online AUC@300 (higher is better) and objects broken while learning (log scale, lower is better)
suite_parent        per task: objects broken in childhood, raised by the last generation's grown MU vs alone vs oracle parent
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "font.size": 9, "axes.titlesize": 10, "legend.frameon": False, "lines.linewidth": 1.8})
TASKS = ("grasp", "push", "twist", "press", "drawer")
AG = {"mu2e5": ("MU-2 (no training)", "#2a78d6", "-"), "mu2e2": ("MU-2 (no training)", "#2a78d6", "-"),
      "mu2e_noemotion": ("MU-2 without emotion", "#8fb9e8", "--"),
      "ladder": ("ladder rule", "#1baf7a", "--"),
      "rl2": ("RL²", "#eda100", "-"), "varibad": ("VariBAD", "#7d6bd6", "-"),
      "ppo": ("PPO", "#eb6834", "-"), "td3": ("TD3", "#e87ba4", "-"),
      "oracle": ("oracle", INK, ":")}


def load(root, sub):
    runs = {}
    for f in sorted(glob.glob(f"{root}/{sub}/mubench/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            runs.setdefault(a, []).extend(lst)
    return runs


def fig_learning(root, out):
    fig, axs = plt.subplots(1, len(TASKS), figsize=(18, 3.6), sharey=True)
    for ax, t in zip(axs, TASKS):
        runs = load(root, t)
        for a, (lab, c, ls) in AG.items():
            S = [x["online"]["score"] for x in runs.get(a, []) if "online" in x]
            if not S:
                continue
            N = min(len(s) for s in S); w = max(2, min(100, N // 3))
            R = np.array([np.convolve(np.array(s[:N]), np.ones(w) / w, mode="valid") for s in S]); xs = np.arange(w, N + 1)
            m, se = R.mean(0), R.std(0) / np.sqrt(len(R))
            ax.plot(xs, m, color=c, linestyle=ls, label=lab); ax.fill_between(xs, m - se, m + se, color=c, alpha=0.15, linewidth=0)
        ax.set_xscale("log"); ax.set_title(t, loc="left"); ax.set_xlabel("objects experienced (log)")
    axs[0].set_ylabel("score per object (rolling 100)")
    axs[-1].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Learning while acting on five manipulation tasks: the same 3,000-object stream for every agent (mean ± s.e.)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(); fig.savefig(f"{out}/suite_learning.png", dpi=150); plt.close(fig)


def fig_eval(root, out):
    fig, axs = plt.subplots(1, len(TASKS), figsize=(18, 3.6), sharey=True)
    for ax, t in zip(axs, TASKS):
        runs = load(root, t)
        for a, (lab, c, ls) in AG.items():
            E = [x["eval_curve"] for x in runs.get(a, []) if "eval_curve" in x]
            if not E:
                continue
            ks = sorted(E[0], key=int); xs = [int(k) for k in ks]
            S = np.array([[e[k]["score"] for k in ks] for e in E]); m, se = S.mean(0), S.std(0) / np.sqrt(len(S))
            ax.plot(xs, m, color=c, linestyle=ls, marker="o", markersize=2.5, label=f"{lab} ({S.mean():.3f})")
            ax.fill_between(xs, m - se, m + se, color=c, alpha=0.15, linewidth=0)
        ax.set_xscale("log"); ax.set_title(t, loc="left"); ax.set_xlabel("objects before the frozen evaluation (log)")
        ax.legend(fontsize=6.5, loc="lower right")
    axs[0].set_ylabel("frozen score, fixed 60-object set")
    fig.suptitle("Standard RL evaluation curves on every task (frozen, greedy; MU frozen too). In brackets: the curve's AUC",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(); fig.savefig(f"{out}/suite_eval.png", dpi=150); plt.close(fig)


def fig_auc_breaks(root, out):
    agents = [a for a in AG if a != "oracle"]
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.2))
    bw = 0.8 / len(agents)
    for j, (key, ylab) in enumerate((("auc", "online AUC@300 (higher is better)"), ("breaks", "objects broken while learning (log)"))):
        ax = axs[j]
        for i, a in enumerate(agents):
            vals, errs = [], []
            for t in TASKS:
                runs = load(root, t)
                v = [float(np.mean(x["online"]["score"][:300])) if key == "auc" else float(np.sum(x["online"]["broke"]))
                     for x in runs.get(a, []) if "online" in x]
                vals.append(np.mean(v) if v else np.nan); errs.append(np.std(v) / np.sqrt(len(v)) if v else 0)
            ax.bar(np.arange(len(TASKS)) + (i - (len(agents) - 1) / 2) * bw, np.maximum(vals, 0.5 if key == "breaks" else 0),
                   yerr=errs, width=bw, color=AG[a][1], label=AG[a][0], edgecolor=SURF, linewidth=1, error_kw=dict(lw=0.8))
        ax.set_xticks(range(len(TASKS))); ax.set_xticklabels(TASKS); ax.set_ylabel(ylab)
        if key == "breaks":
            ax.set_yscale("log")
        else:
            ax.set_ylim(0.3, 1.0)
    axs[0].legend(fontsize=7.5, ncol=2, loc="lower left")
    fig.suptitle("Every task: learning efficiency (left) and irreversible mistakes while learning (right)", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(); fig.savefig(f"{out}/suite_auc_breaks.png", dpi=150); plt.close(fig)


def fig_parent(root, out):
    P = "mu2eg5" if glob.glob(f"{root}/gen_grasp/mubench/mubench_mu2eg5*") else "mu2eg2"
    arms = {f"{P}_alone": ("alone", "#52514e"), f"{P}_calls": ("parent answers calls only", "#eda100"),
            P: ("raised by the last generation's grown MU", "#2a78d6"), f"{P}_oracle": ("raised by an oracle parent", INK)}
    fig, ax = plt.subplots(figsize=(12, 4)); bw = 0.8 / len(arms)
    for i, (a, (lab, c)) in enumerate(arms.items()):
        vals, errs = [], []
        for t in TASKS:
            runs = load(root, f"gen_{t}")
            v = [float(np.mean([sum(d[g]["broke"][:300]) for g in range(1, len(d))])) for x in runs.get(a, []) for d in [x["dynasty"]]]
            vals.append(np.mean(v) if v else np.nan); errs.append(np.std(v) / np.sqrt(len(v)) if v else 0)
        ax.bar(np.arange(len(TASKS)) + (i - (len(arms) - 1) / 2) * bw, vals, yerr=errs, width=bw, color=c, label=lab,
               edgecolor=SURF, linewidth=1, error_kw=dict(lw=0.8))
    ax.set_xticks(range(len(TASKS))); ax.set_xticklabels(TASKS); ax.set_ylabel("objects broken in childhood (first 300)")
    ax.legend(fontsize=8); ax.set_title("Parent and child across generations, on every task (generations 1-2; mean ± s.e.)", loc="left")
    fig.tight_layout(); fig.savefig(f"{out}/suite_parent.png", dpi=150); plt.close(fig)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "Step 1/results/suite_remote/suite")
    out = os.path.join(ROOT, "figures", "suite"); os.makedirs(out, exist_ok=True)
    fig_learning(root, out); fig_eval(root, out); fig_auc_breaks(root, out); fig_parent(root, out)
    print("figures ->", out, sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
