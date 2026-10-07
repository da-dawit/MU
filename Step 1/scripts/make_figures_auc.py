"""Learning-efficiency figures (OBS 5.54) -> igen_emergent/figures/auc/.

  python "Step 1/scripts/make_figures_auc.py" [--mubench "Step 1/results/v22_remote/v22/mubench"]

grid_mu1_vs_ppo       MU-1 (no training: learning by living) vs vanilla PPO's training curve, on the same axis of
                      environment steps (one MU-1 rollout = one PPO update = 256 envs x 128 steps), both worlds
mubench_learning      score per object (rolling 100) along the SAME 3,000-object stream, every agent learning as it goes
mubench_auc           AUC@100/300/1000/3000 (mean score over the first n objects)
mubench_breaks        objects broken so far (irreversible mistakes made while learning)
"""
import argparse, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7d6bd6", "#52514e", "#8fb9e8"]
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "font.size": 10, "axes.titlesize": 11, "legend.frameon": False, "lines.linewidth": 2})
STEP = 256 * 128
AG = {"mu2e": ("MU-2 with emotion (no training)", PAL[0], "-"), "mu2v24": ("MU-2 v2.4 (no training)", PAL[7], "--"),
      "mu2v23": ("MU-2 v2.3 (no training)", PAL[0], "-"), "mu2v22": ("MU-2 v2.2 (no training)", PAL[7], "-"),
      "mu2v2": ("MU-2 v2 (no training)", "#a9c7ee", "-"),
      "ladder": ("ladder rule (fixed)", PAL[2], "--"),
      "rl2": ("RL² (meta-RL)", PAL[3], "-"), "varibad": ("VariBAD (meta-RL, belief)", PAL[5], "-"),
      "ppo": ("PPO", PAL[1], "-"), "td3": ("TD3 (continuous force)", PAL[4], "-"), "pg": ("PG-bandit", PAL[6], "-"),
      "oracle": ("oracle (knows the physics)", INK, ":")}


def fig_grid(out):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, world in zip(axs, ("stable", "flip")):
        M = [np.array(json.load(open(f))["curves"][0]["perf"])        # the long lives (4.9 M steps) when they exist
             for f in sorted(glob.glob(os.path.join(ROOT, f"Step 1/results/v22_remote/v22/mu_long/mu_full_{world}/mu_seed*.json")))]
        if not M:
            M = [np.array(json.load(open(f))["curves"][0]["perf"])
                 for root in (os.path.join(ROOT, "Step 1/results/und_remote/und/mu"), os.path.join(ROOT, "Step 1/results/v1_remote/v1/mu"))
                 for f in sorted(glob.glob(f"{root}/mu_full_{world}/mu_seed*.json"))]
        P = [json.load(open(f))["logs"][0] for f in sorted(glob.glob(os.path.join(ROOT, f"Step 1/results/pem_remote/pem/runs/pem_plain_{world}/vanilla_seed?.json")))]
        if not M or not P:
            continue
        H = min(len(c) for c in M); m = np.array([c[:H] for c in M])
        x = (np.arange(H) + 1) * STEP / 1e6
        ax.plot(x, m.mean(0), color=PAL[0], label=f"MU-1: no training, learning by living ({len(M)} seeds)")
        ax.fill_between(x, m.mean(0) - m.std(0), m.mean(0) + m.std(0), color=PAL[0], alpha=0.15, linewidth=0)
        u = np.array([d["u"] for d in P[0]]); lv = np.array([[d["level"] for d in p] for p in P])
        xp = (u + 1) * STEP / 1e6
        ax.plot(xp, lv.mean(0), color=PAL[1], label=f"vanilla PPO: training ({len(P)} seeds)")
        ax.fill_between(xp, lv.mean(0) - lv.std(0), lv.mean(0) + lv.std(0), color=PAL[1], alpha=0.15, linewidth=0)
        ax.axvspan(0, H * STEP / 1e6, color=INK2, alpha=0.05, linewidth=0)
        auc_m = m.mean(1).mean(); auc_p = np.mean([l[u < H].mean() for l in lv])
        ax.text(0.03, 0.04, f"AUC over the first {H * STEP / 1e6:.2f} M steps:  MU-1 {auc_m:+.3f}   PPO {auc_p:+.3f}",
                transform=ax.transAxes, fontsize=9)
        ax.set_xlabel("environment steps (millions)"); ax.set_title(f"{world} world", loc="left")
    axs[0].set_ylabel("level (higher is better; sampled actions)"); axs[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Learning efficiency in the grid: MU-1 (no training) vs vanilla PPO (training) on the same environment steps",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{out}/grid_mu1_vs_ppo.png", dpi=150); plt.close(fig)


def load(root):
    runs = {}
    for f in sorted(glob.glob(f"{root}/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            if all("online" in x for x in lst):
                runs.setdefault(a, []).extend(lst)
    return runs


def fig_mubench(runs, out):
    agents = [a for a in AG if a in runs]
    if not agents:
        return
    N = min(len(x["online"]["score"]) for a in agents for x in runs[a])
    w = 100 if N >= 300 else max(5, N // 6)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for a in agents:
        name, c, ls = AG[a]
        S = np.array([x["online"]["score"][:N] for x in runs[a]])
        R = np.array([np.convolve(s, np.ones(w) / w, mode="valid") for s in S])
        xs = np.arange(w, N + 1)
        ax.plot(xs, R.mean(0), color=c, linestyle=ls, label=name)
        ax.fill_between(xs, R.mean(0) - R.std(0), R.mean(0) + R.std(0), color=c, alpha=0.12, linewidth=0)
    ax.set_xscale("log"); ax.set_xlabel("objects experienced (the same stream for every agent; log scale)")
    ax.set_ylabel(f"score per object (rolling {w})"); ax.legend(fontsize=8, loc="lower right", ncol=2)
    ax.set_title("Learning while acting: MU-2 is competent within its first objects; deep RL needs hundreds to thousands", loc="left", fontsize=10.5)
    fig.tight_layout(); fig.savefig(f"{out}/mubench_learning.png", dpi=150); plt.close(fig)
    ns = [n for n in (100, 300, 1000, 3000) if n <= N] or [N]
    fig, ax = plt.subplots(figsize=(10, 4.2)); bw = 0.8 / len(agents)
    for i, a in enumerate(agents):
        vals = [np.mean([np.mean(x["online"]["score"][:n]) for x in runs[a]]) for n in ns]
        ax.bar(np.arange(len(ns)) + (i - (len(agents) - 1) / 2) * bw, vals, width=bw, color=AG[a][1], label=AG[a][0], edgecolor=SURF)
    ax.set_xticks(range(len(ns))); ax.set_xticklabels([f"AUC@{n}" for n in ns]); ax.set_ylabel("mean score over the first n objects")
    ax.set_ylim(min(0, ax.get_ylim()[0]), 1.0); ax.legend(fontsize=8, ncol=2, loc="lower right")
    ax.set_title("Area under the learning curve (higher = learned faster and better)", loc="left")
    fig.tight_layout(); fig.savefig(f"{out}/mubench_auc.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for a in agents:
        B = np.array([np.cumsum(x["online"]["broke"][:N]) for x in runs[a]])
        ax.plot(np.arange(1, N + 1), B.mean(0), color=AG[a][1], linestyle=AG[a][2], label=AG[a][0])
    ax.set_xscale("log"); ax.set_xlabel("objects experienced (log scale)"); ax.set_ylabel("objects broken so far")
    ax.legend(fontsize=8, ncol=2); ax.set_title("Irreversible mistakes made while learning", loc="left")
    fig.tight_layout(); fig.savefig(f"{out}/mubench_breaks.png", dpi=150); plt.close(fig)


def fig_eval(root, out):
    """The standard RL evaluation curve: a frozen copy scored on a fixed 60-object set after the first n objects."""
    runs = {}
    for f in sorted(glob.glob(f"{root}/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            if all("eval_curve" in x for x in lst):
                runs.setdefault(a, []).extend(lst)
    agents = [a for a in AG if a in runs]
    if not agents:
        return
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for a in agents:
        name, c, ls = AG[a]
        ks = sorted(runs[a][0]["eval_curve"], key=int)
        S = np.array([[x["eval_curve"][k]["score"] for k in ks] for x in runs[a]])
        xs = np.array([int(k) for k in ks]); auc = S.mean(1)
        ax.plot(xs, S.mean(0), color=c, linestyle=ls, marker="o", markersize=3.5,
                label=f"{name} — AUC {auc.mean():.3f}")
        ax.fill_between(xs, S.mean(0) - S.std(0), S.mean(0) + S.std(0), color=c, alpha=0.12, linewidth=0)
    ax.set_xscale("log"); ax.set_xlabel("objects experienced before the frozen evaluation (log scale)")
    ax.set_ylabel("frozen score on a fixed 60-object set"); ax.legend(fontsize=8, loc="lower right", ncol=2)
    ax.set_title("Evaluation curves (standard RL reporting: frozen, greedy; MU frozen too — no memory writes, no exploration)",
                 loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{out}/mubench_eval_curve.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mubench", default=os.path.join(ROOT, "Step 1/results/v23_remote/v23/mubench"))
    ap.add_argument("--out", default=os.path.join(ROOT, "figures", "auc"))
    ap.add_argument("--agents", nargs="+", default=None, help="only these agents (default: every known agent present)")
    ap.add_argument("--no-grid", action="store_true", help="skip the MU-1 grid figure")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.agents:
        for k in [k for k in AG if k not in a.agents]:
            AG.pop(k)
    if not a.no_grid:
        fig_grid(a.out)
    fig_mubench(load(a.mubench), a.out)
    fig_eval(a.mubench, a.out)
    print("figures ->", a.out, sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
