"""Parent and child across generations (OBS 5.63) -> igen_emergent/figures/gen/

  python "Step 1/scripts/make_figures_gen.py" ["Step 1/results/gen_remote/gen"]

gen_childhood_breaks   objects broken in childhood (the first 300 objects), per generation and arm
gen_weaning            the parent's help per object over the child's age (calls + warnings), raised generations
gen_lifetime_breaks    objects broken so far over the whole life: protected childhood, then the parent leaves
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
                     "font.size": 10, "axes.titlesize": 11, "legend.frameon": False, "lines.linewidth": 2})
LEAVE = 300
# arm: (label, colour, line style)
ARMS = {"mu2eg_alone": ("alone (no parent)", "#52514e", "-"),
        "mu2eg_calls": ("parent answers calls only", "#eda100", "--"),
        "mu2eg": ("raised by the last generation's grown MU", "#2a78d6", "-"),
        "mu2eg_oracle": ("raised by a parent who knows the physics", INK, ":")}


def load(root):
    runs = {}
    for f in sorted(glob.glob(f"{root}/mubench/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            runs.setdefault(a, []).extend(x["dynasty"] for x in lst if "dynasty" in x)
    return runs


def ci(v, n=2000):
    rng = np.random.default_rng(0); v = np.asarray(v, float)
    s = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return v.mean(), np.percentile(s, 2.5), np.percentile(s, 97.5)


def fig_childhood(runs, out):
    arms = [a for a in ARMS if a in runs]; G = min(len(d) for a in arms for d in runs[a])
    fig, ax = plt.subplots(figsize=(10, 4.4)); bw = 0.8 / len(arms)
    for i, a in enumerate(arms):
        lab, c, _ = ARMS[a]
        for g in range(G):
            m, lo, hi = ci([sum(d[g]["broke"][:LEAVE]) for d in runs[a]])
            x = g + (i - (len(arms) - 1) / 2) * bw
            ax.bar(x, m, width=bw * 0.92, color=c, edgecolor=SURF, linewidth=2, label=lab if g == 0 else None,
                   hatch="///" if a == "mu2eg_calls" else None)
            ax.plot([x, x], [lo, hi], color=INK2, linewidth=1.2)
            ax.text(x, hi + 0.12, f"{m:.1f}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(range(G))
    ax.set_xticklabels(["generation 0\n(everyone alone: the first generation)"] +
                       [f"generation {g}\n({'child' if g == 1 else 'grandchild'} of a grown MU)" for g in range(1, G)])
    ax.set_ylabel("objects broken in childhood (first 300)")
    ax.set_ylim(0, 11); ax.legend(fontsize=8.5, loc="upper center", ncol=2)
    ax.set_title("A grown parent who WATCHES keeps its child from breaking things: 1 instead of 6 per childhood\n"
                 "(20 fresh seeds, 95% CI; a parent who only answers calls barely helps: a confidently wrong child does not ask)",
                 loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{out}/gen_childhood_breaks.png", dpi=150); plt.close(fig)


def fig_weaning(runs, out):
    fig, ax = plt.subplots(figsize=(10, 4.2)); w = 25
    for a in ("mu2eg", "mu2eg_oracle", "mu2eg_calls"):
        if a not in runs:
            continue
        lab, c, ls = ARMS[a]
        H = np.array([np.array(d[g]["calls"][:LEAVE]) + np.array(d[g]["warns"][:LEAVE]) for d in runs[a] for g in range(1, len(d))], float)
        R = np.array([np.convolve(h, np.ones(w) / w, mode="valid") for h in H]); xs = np.arange(w, LEAVE + 1)
        ax.plot(xs, R.mean(0), color=c, linestyle=ls, label=lab)
        ax.fill_between(xs, R.mean(0) - R.std(0) / np.sqrt(len(R)), R.mean(0) + R.std(0) / np.sqrt(len(R)), color=c, alpha=0.15, linewidth=0)
    ax.set_xlabel("the child's age (objects it has lived)"); ax.set_ylabel(f"parent's help per object (rolling {w})")
    ax.set_ylim(0, None); ax.legend(fontsize=8.5)
    ax.set_title("Weaning emerges: the parent steps in less as the child learns (its attention also costs more with age)",
                 loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{out}/gen_weaning.png", dpi=150); plt.close(fig)


def fig_lifetime(runs, out):
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for a in ARMS:
        if a not in runs:
            continue
        lab, c, ls = ARMS[a]
        B = np.array([np.cumsum(d[g]["broke"]) for d in runs[a] for g in range(1, len(d))], float)
        xs = np.arange(1, B.shape[1] + 1)
        ax.plot(xs, B.mean(0), color=c, linestyle=ls, label=lab)
        ax.text(xs[-1] + 8, B.mean(0)[-1], f"{B.mean(0)[-1]:.1f}", va="center", fontsize=8, color=INK2)
    ax.axvline(LEAVE, color=INK2, linewidth=1, linestyle="--")
    ax.text(LEAVE + 6, ax.get_ylim()[1] * 0.95, "the parent leaves", fontsize=8.5, color=INK2, va="top")
    ax.set_xlabel("the child's age (objects it has lived)"); ax.set_ylabel("objects broken so far")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set_title("Protected childhood, then the cost: children raised by the grown MU catch up on some breaks after it leaves\n"
                 "(fewer over the whole life all the same; generations 1-2, 20 seeds)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{out}/gen_lifetime_breaks.png", dpi=150); plt.close(fig)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "Step 1/results/gen_remote/gen")
    out = os.path.join(ROOT, "figures", "gen"); os.makedirs(out, exist_ok=True)
    runs = load(root)
    fig_childhood(runs, out); fig_weaning(runs, out); fig_lifetime(runs, out)
    print("figures ->", out, sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
