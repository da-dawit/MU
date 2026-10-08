"""The changing world (OBS 5.70) -> igen_emergent/figures/nonstat/

  python "Step 1/scripts/make_figures_nonstat.py" ["Step 1/results/nonstat_remote/nonstat"]

nonstat_learning   one panel per task: score per object (rolling 100) along the same changing 3,000-object stream, the
                   changed-world stretches shaded; every agent learns as it goes
nonstat_emotion    one panel per task: MU-2 with emotion minus MU-2 without emotion (rolling 100, mean and 95% band over
                   seeds): where emotion buys performance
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
                     "font.size": 9, "axes.titlesize": 10, "legend.frameon": False, "lines.linewidth": 1.6})
TASKS = ("grasp", "push", "twist", "press", "drawer")
AG = {"mu2e5": ("MU-2 (no training)", "#2a78d6", "-"), "mu2e_noemotion": ("MU-2 without emotion", "#8fb9e8", "--"),
      "varibad": ("VariBAD", "#7d6bd6", "-"), "rl2": ("RL²", "#eda100", "-"), "sb3ppo": ("PPO (Stable-Baselines3)", "#eb6834", "-"),
      "sb3td3": ("TD3 (Stable-Baselines3)", "#e87ba4", "-"), "oracle": ("oracle", INK, ":")}
P, W = 500, 100


def load(root, t):
    runs = {}
    for f in sorted(glob.glob(f"{root}/{t}/mubench/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            runs.setdefault(a, []).extend(np.array(x["online"]["score"], float) for x in lst if "online" in x)
    return runs


def shade(ax, N):
    for s in range(P, N, 2 * P):
        ax.axvspan(s, min(s + P, N), color="#9ec7ef", alpha=0.18, linewidth=0)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "Step 1/results/nonstat_remote/nonstat")
    out = os.path.join(ROOT, "figures", "nonstat"); os.makedirs(out, exist_ok=True)
    roll = lambda s: np.convolve(s, np.ones(W) / W, mode="valid")
    fig, axs = plt.subplots(1, len(TASKS), figsize=(18, 3.6), sharey=True)
    for ax, t in zip(axs, TASKS):
        runs = load(root, t)
        for a, (lab, c, ls) in AG.items():
            if a not in runs:
                continue
            R = np.array([roll(s) for s in runs[a]]); xs = np.arange(W, R.shape[1] + W)
            ax.plot(xs, R.mean(0), color=c, linestyle=ls, label=lab)
        shade(ax, 3000); ax.set_title(t, loc="left"); ax.set_xlabel("objects (blue: the changed world)")
    axs[0].set_ylabel("score per object (rolling 100)"); axs[-1].legend(fontsize=7, loc="lower right")
    fig.suptitle("A changing world: every 500 objects the world changes (wet / sticky / cold / swollen) and changes back",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(); fig.savefig(f"{out}/nonstat_learning.png", dpi=150); plt.close(fig)
    fig, axs = plt.subplots(1, len(TASKS), figsize=(18, 3.2), sharey=True)
    for ax, t in zip(axs, TASKS):
        runs = load(root, t)
        if "mu2e5" not in runs or "mu2e_noemotion" not in runs:
            continue
        D = np.array([roll(a) - roll(b) for a, b in zip(runs["mu2e5"], runs["mu2e_noemotion"])])
        xs = np.arange(W, D.shape[1] + W); m = D.mean(0); se = D.std(0) / np.sqrt(len(D))
        ax.plot(xs, m, color="#2a78d6"); ax.fill_between(xs, m - 1.96 * se, m + 1.96 * se, color="#2a78d6", alpha=0.18, linewidth=0)
        ax.axhline(0, color=INK2, linewidth=0.8); shade(ax, 3000)
        ax.set_title(f"{t}: emotion − no emotion, AUC {np.mean([a.mean() - b.mean() for a, b in zip(runs['mu2e5'], runs['mu2e_noemotion'])]):+.4f}", loc="left")
        ax.set_xlabel("objects (blue: the changed world)")
    axs[0].set_ylabel("score difference (rolling 100)")
    fig.suptitle("Where emotion buys performance: MU-2 with emotion minus the same MU-2 without it (mean and 95% band, 10 seeds)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(); fig.savefig(f"{out}/nonstat_emotion.png", dpi=150); plt.close(fig)
    print("figures ->", out, sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
