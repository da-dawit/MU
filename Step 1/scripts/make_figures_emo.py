"""Emotion in MU-2 (OBS 5.62) -> igen_emergent/figures/emo/

  python "Step 1/scripts/make_figures_emo.py" ["Step 1/results/emo_remote/emo"]

emo_changed_world   after the world changes (bricks and full jars turn WET: same look, about twice the grip needed),
                    first-try success on the k-th wet object met
emo_grip_economy    how hard each agent grips the familiar objects it has learned, against the oracle's minimum safe grip
"""
import collections, glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "font.size": 10, "axes.titlesize": 11, "legend.frameon": False, "lines.linewidth": 2})
AG = {"mu2e": ("MU-2 with emotion", "#2a78d6", "-", "o"),
      "mu2e_noemotion": ("MU-2 without emotion", "#8fb9e8", "--", "s"),
      "ppo": ("PPO (trained on 3,000)", "#eb6834", "-", "^"),
      "td3": ("TD3 (trained on 3,000)", "#e87ba4", "-", "v"),
      "varibad": ("VariBAD (trained on 3,000)", "#7d6bd6", "-", "D"),
      "rl2": ("RL² (trained on 3,000)", "#eda100", "-", "P"),
      "oracle": ("oracle (knows the physics)", INK, ":", None)}


def load(root):
    runs = {}
    for f in sorted(glob.glob(f"{root}/mubench/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            runs.setdefault(a, []).extend(lst)
    return runs


def fig_changed(runs, out, K=8):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for a, (lab, c, ls, mk) in AG.items():
        if a not in runs:
            continue
        by = collections.defaultdict(list)
        for x in runs[a]:
            k = 0
            for r in x.get("changed_rows", []):
                if r["family"].endswith("_wet"):
                    by[k].append(r["first_try"] == "held"); k += 1
        ks = [k for k in range(K) if len(by[k]) >= 5]
        ax.plot([k + 1 for k in ks], [np.mean(by[k]) for k in ks], color=c, linestyle=ls, marker=mk, markersize=5, label=lab)
    ax.set_xlabel("the k-th WET object met after the change (same look as before, about twice the grip needed)")
    ax.set_ylabel("first-try success"); ax.set_ylim(-0.03, 1.05); ax.legend(fontsize=8, ncol=2, loc="lower right")
    ax.set_title("After one surprise, MU-2 with emotion lets its old memory go and grips right; without emotion it never does\n"
                 "(10 fresh seeds; the trained RL agents are barely affected only because they grip 2-4x harder than needed)",
                 loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{out}/emo_changed_world.png", dpi=150); plt.close(fig)


def fig_grip(runs, out):
    rows = []
    for a, (lab, c, ls, mk) in AG.items():
        if a not in runs:
            continue
        F = [[t["F"] for t in r["trail"] if t["kind"] == "grasp"][-1] for x in runs[a] for r in x["familiar_rows"]
             if any(t["kind"] == "grasp" for t in r["trail"])]
        rows.append((lab, c, float(np.mean(F))))
    rows.sort(key=lambda z: z[2])
    fig, ax = plt.subplots(figsize=(10, 3.8)); ax.set_axisbelow(True)
    ax.barh(range(len(rows)), [z[2] for z in rows], color=[z[1] for z in rows], edgecolor=SURF, height=0.7)
    for i, z in enumerate(rows):
        ax.text(z[2] + 0.3, i, f"{z[2]:.1f} N", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([z[0] for z in rows], fontsize=8.5)
    ax.set_xlabel("mean grip on familiar objects (newtons)")
    ax.set_title("Grip economy: MU-2 grips like the oracle (just enough, with a margin); deep RL squeezes 2-4x harder",
                 loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{out}/emo_grip_economy.png", dpi=150); plt.close(fig)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "Step 1/results/emo_remote/emo")
    out = os.path.join(ROOT, "figures", "emo"); os.makedirs(out, exist_ok=True)
    runs = load(root)
    fig_changed(runs, out); fig_grip(runs, out)
    print("figures ->", out, sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
