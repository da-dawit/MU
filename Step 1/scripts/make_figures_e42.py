"""Figures for the ADR-E42 co-regulation batch (OBS 5.30) -> igen_emergent/figures/e42/.

Usage: python "Step 1/scripts/make_figures_e42.py" [--runs "Step 1/results/e42_remote/e42/runs"]
Palette: the dataviz reference categorical slots in fixed order (blue, orange, aqua, yellow, magenta),
one colour per arm everywhere; every figure has a legend and direct labels (yellow is below 3:1 on white).
"""
import argparse, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
ARMS = ["care_learned", "care_none", "care_blind", "care_noinnate", "plain_ppo"]
LABEL = {"care_learned": "responsive caregiver", "care_none": "nobody listens", "care_blind": "blind care",
         "care_noinnate": "caregiver, no innate response", "plain_ppo": "plain PPO"}
COL = dict(zip(ARMS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "font.size": 10, "axes.titlesize": 11, "legend.frameon": False, "lines.linewidth": 2})


def runs(root, arm):
    return [json.load(open(f)) for f in sorted(glob.glob(f"{root}/{arm}/*_seed?.json"))]


def probes(root, arm):
    return [json.load(open(f)) for f in sorted(glob.glob(f"{root}/{arm}/*_probes.json"))]


def by_age(rs, key, nb=10):
    """mean of a logged per-update statistic over the child's age (0..1), across seeds and generations"""
    xs, ys = [], []
    for r in rs:
        for gl in r["logs"]:
            n = max(e["u"] for e in gl) + 1
            for e in gl:
                if key in e and e[key] == e[key]:
                    xs.append(e["u"] / n); ys.append(e[key])
    xs, ys = np.array(xs), np.array(ys)
    edges = np.linspace(0, 1, nb + 1); c = (edges[:-1] + edges[1:]) / 2
    m = [ys[(xs >= a) & (xs < b)].mean() if ((xs >= a) & (xs < b)).any() else np.nan for a, b in zip(edges[:-1], edges[1:])]
    return c, np.array(m)


def fig_deployed(root, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, a in enumerate(ARMS):
        v = np.array([r["deployed"]["level"] for r in runs(root, a)])
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.12, .12, len(v)), v, s=36, color=COL[a],
                   edgecolor=SURF, linewidth=1.5, zorder=3)
        ax.errorbar(i + 0.28, v.mean(), yerr=v.std(ddof=1), fmt="s", ms=7, color=INK, capsize=4, lw=1.5, zorder=4)
        ax.annotate(f"{v.mean():+.3f}", (i + 0.36, v.mean()), va="center", fontsize=9, color=INK2)
    ax.set_xticks(range(len(ARMS))); ax.set_xticklabels([LABEL[a] for a in ARMS], rotation=15, ha="right")
    ax.set_ylabel("level, deployed ALONE (higher = better)")
    ax.set_title("Alone, the responsively raised child matches plain PPO (d +0.5);\ncare that ignores the child's signals creates dependence", loc="left")
    fig.tight_layout(); fig.savefig(f"{out}/e42_1_deployed_alone.png", dpi=160, bbox_inches="tight"); plt.close(fig)


def fig_distress_weaning(root, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.3})
    ax = axes[0]
    for a in ("care_learned", "care_none", "care_blind", "care_noinnate"):
        rs = runs(root, a)
        c, n = by_age(rs, "cry_needy"); _, s = by_age(rs, "cry_sated")
        ax.plot(c, n - s, color=COL[a], marker="o", ms=4, label=LABEL[a])
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xlabel("child's age (fraction of its life)"); ax.set_ylabel("P(cry | needy) − P(cry | sated)")
    ax.set_title("Honest crying appears in infancy,\nonly if someone answers", loc="left")
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 1.0))
    ax = axes[1]
    for a in ("care_learned", "care_blind"):
        c, t = by_age(runs(root, a), "tend_rate")
        ax.plot(c, t, color=COL[a], marker="o", ms=4, label=LABEL[a])
        ax.annotate(LABEL[a], (c[-1], t[-1]), xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xlabel("child's age (fraction of its life)"); ax.set_ylabel("fraction of steps tended")
    ax.set_title("Weaning emerges from\nthe rising cost of care", loc="left")
    fig.tight_layout(); fig.savefig(f"{out}/e42_2_distress_and_weaning.png", dpi=160, bbox_inches="tight"); plt.close(fig)


def fig_poison(root, out):
    """Left: level over time after the poisoning (the start-up transient before step 128 is cut). Right: the
    statistics per seed — within-life improvement (late − early; ours recover, plain does not) and the
    PRE-REGISTERED deficit (late − before), which ties. Both are shown so the figure cannot overclaim."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.35})
    ax = axes[0]
    for a in ("care_learned", "care_none", "plain_ppo"):
        B = np.array([p["ADAPT"]["poison_frozen"]["level_bins"] for p in probes(root, a)])[:, 2:]
        t = (np.arange(B.shape[1]) + 2) * 64 + 32
        m, sd = B.mean(0), B.std(0)
        ax.plot(t, m, color=COL[a], label=LABEL[a]); ax.fill_between(t, m - sd, m + sd, color=COL[a], alpha=0.12, lw=0)
    ax.axvline(256, color=INK2, lw=1, ls="--")
    ax.text(262, ax.get_ylim()[1], "food turns poisonous", fontsize=8, color=INK2, va="top")
    ax.set_xlabel("step (all learning off, belief tables frozen)"); ax.set_ylabel("level per 64-step bin (mean ± sd)")
    ax.set_title("After the poisoning, weights frozen", loc="left"); ax.legend(fontsize=8, loc="lower right")
    ax = axes[1]
    arms = ("care_learned", "care_none", "care_noinnate", "care_blind", "plain_ppo")
    for i, a in enumerate(arms):
        P = [p["ADAPT"]["poison_frozen"] for p in probes(root, a)]
        imp = np.array([q["L_late"] - q["L_early"] for q in P]); dfc = np.array([q["L_late"] - q["L_pre"] for q in P])
        ax.scatter(np.full(len(imp), i - 0.15), imp, color=COL[a], s=26, zorder=3)
        ax.scatter(np.full(len(dfc), i + 0.15), dfc, facecolor=SURF, edgecolor=COL[a], s=26, lw=1.5, zorder=3)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(len(arms))); ax.set_xticklabels([LABEL[a] for a in arms], rotation=20, ha="right", fontsize=8)
    ax.set_title("Ours recover within life; plain PPO does not.\nThe pre-registered deficit ties.", loc="left")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK, label="improvement (late − early)"),
                       Line2D([], [], marker="o", ls="", markerfacecolor=SURF, markeredgecolor=INK, label="pre-registered deficit (late − before)")],
              fontsize=7.5, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{out}/e42_3_poison_recovery.png", dpi=160, bbox_inches="tight"); plt.close(fig)


def fig_lesion(root, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, a in enumerate(ARMS):
        P = probes(root, a)
        L = np.array([p["ADAPT"]["poison_live"]["L_late"] - p["ADAPT"]["poison_live"]["L_early"] for p in P])
        Z = np.array([p["ADAPT"]["poison_live_zlesion"]["L_late"] - p["ADAPT"]["poison_live_zlesion"]["L_early"] for p in P])
        for l, z in zip(L, Z):
            ax.plot([i - 0.15, i + 0.15], [l, z], color=COL[a], alpha=0.35, lw=1)
        ax.scatter([i - 0.15] * len(L), L, color=COL[a], s=30, zorder=3, label="affect z intact" if i == 0 else None)
        ax.scatter([i + 0.15] * len(Z), Z, facecolor=SURF, edgecolor=COL[a], s=30, zorder=3, lw=1.5,
                   label="affect z switched off" if i == 0 else None)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(len(ARMS))); ax.set_xticklabels([LABEL[a] for a in ARMS], rotation=15, ha="right")
    ax.set_ylabel("within-life improvement after poisoning")
    ax.set_title("The thesis test: switching off the affect channel reduces recovery\nin our agents, not in plain PPO", loc="left")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK, label="affect z intact"),
                       Line2D([], [], marker="o", ls="", markerfacecolor=SURF, markeredgecolor=INK, label="affect z switched off")],
              fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(f"{out}/e42_4_z_lesion.png", dpi=160, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ROOT, "Step 1", "results", "e42_remote", "e42", "runs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "figures", "e42"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    fig_deployed(a.runs, a.out); fig_distress_weaning(a.runs, a.out); fig_poison(a.runs, a.out); fig_lesion(a.runs, a.out)
    print("wrote", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
