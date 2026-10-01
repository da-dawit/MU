"""Figures for the parallel emotion-memory batch (ADR-E46, OBS 5.43) -> igen_emergent/figures/pem/.

Usage: python "Step 1/scripts/make_figures_pem.py" [--runs "Step 1/results/pem_remote/pem/runs"]
Same palette and style as make_figures_e42.py. Every point is one seed; bars are seed means.
"""
import argparse, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
ARM = {"parallel": ("PARALLEL\nemotion + memory", "#2a78d6"), "plain": ("plain PPO", "#eb6834"),
       "plaingut": ("plain +\nmemory, direct", "#1baf7a"), "serial": ("serial: memory\nonly via emotion", "#eda100"),
       "parallel_fixedq": ("parallel, link\noff in training", "#e87ba4")}
COND = {"live": ("intact", "#2a78d6"), "tables_frozen": ("memory off", "#eb6834"),
        "zlesion": ("emotion off (z = 0)", "#1baf7a"), "both_off": ("both off", "#e87ba4")}
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "font.size": 10, "axes.titlesize": 11, "legend.frameon": False, "lines.linewidth": 2})


def runs(root, arm):
    return [json.load(open(f)) for f in sorted(glob.glob(f"{root}/{arm}/vanilla_seed?.json"))]


def probes(root, arm):
    return [json.load(open(f)) for f in sorted(glob.glob(f"{root}/{arm}/vanilla_seed?_probes.json"))]


def bars(ax, labels, values, colors, ylabel, fmt="{:+.3f}"):
    """one bar per group (seed mean) with the seeds as dots and the mean written above the bar"""
    for i, (vals, c) in enumerate(zip(values, colors)):
        v = np.asarray(vals, float); m = v.mean()
        ax.bar(i, m, width=0.62, color=c, alpha=0.85, edgecolor=SURF, linewidth=2)
        ax.scatter(np.full(len(v), i) + np.linspace(-0.14, 0.14, len(v)), v, s=18, color=INK, zorder=3)
        y = v.max() if m >= 0 else v.min()                       # label clear of the seed dots
        ax.annotate(fmt.format(m), (i, y), textcoords="offset points", xytext=(0, 7 if m >= 0 else -15),
                    ha="center", color=INK, fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=9); ax.set_ylabel(ylabel)
    ax.axhline(0, color=INK2, linewidth=0.8); ax.margins(y=0.14)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", default=os.path.join(ROOT, "Step 1/results/pem_remote/pem/runs"))
    a = ap.parse_args(); R = a.runs
    out = os.path.join(ROOT, "figures", "pem"); os.makedirs(out, exist_ok=True)

    # 1. parity: deployed level per arm, each world
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw=dict(width_ratios=[4, 3]))
    for ax, world, arms in ((axs[0], "stable", ["plain", "plaingut", "parallel", "serial"]),
                            (axs[1], "flip", ["plain", "parallel", "parallel_fixedq"])):
        vals = [[r["deployed"]["level"] for r in runs(R, f"pem_{x}_{world}")] for x in arms]
        for i, (v, x) in enumerate(zip(vals, arms)):
            v = np.asarray(v); c = ARM[x][1]
            ax.scatter(np.full(len(v), i) + np.linspace(-0.08, 0.08, len(v)), v, s=30, color=c, zorder=3, edgecolor=SURF)
            ax.hlines(v.mean(), i - 0.28, i + 0.28, color=c, linewidth=3)
            ax.annotate(f"{v.mean():+.3f}", (i + 0.3, v.mean()), xytext=(4, -4), textcoords="offset points",
                        fontsize=9, fontweight="bold", color=INK)
        ax.set_xticks(range(len(arms))); ax.set_xticklabels([ARM[x][0] for x in arms], fontsize=9)
        ax.set_xlim(-0.5, len(arms) - 0.2); ax.set_ylabel("level at deployment (higher is better)")
        ax.set_title(f"{world} world" + (": hidden meaning flips" if world == "flip" else ""), loc="left")
    fig.suptitle("P1 — the parallel child matches plain PPO at full scale; the serial one does not\n"
                 "(256 envs, one life, 4 seeds; dots = seeds, bar = mean)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{out}/fig1_parity.png", dpi=150); plt.close(fig)

    # 2. the double dissociation (parallel child), both worlds
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2))
    cond = ["live", "tables_frozen", "zlesion", "both_off"]
    for row, world in enumerate(("stable", "flip")):
        P = [p["BURN"] for p in probes(R, f"pem_parallel_{world}")]
        rep = [[p[c]["contacts_after_first_per_env"] for p in P] for c in cond]
        bars(axs[row, 0], [COND[c][0] for c in cond], rep, [COND[c][1] for c in cond],
             "repeat burns per env after the first", fmt="{:.2f}")
        axs[row, 0].set_title(f"{world} world — MEMORY: repeat burns (lower = learned)", loc="left")
        if world == "stable":
            body = [[p[c]["food_hungry"] - p[c]["food_sated"] for p in P] for c in cond]
            lab = "steps onto food: hungry − sated"
        else:
            body = [[p[c]["rest_injured"] - p[c]["rest_healthy"] for p in P] for c in cond]
            lab = "rests: injured − healthy"
        bars(axs[row, 1], [COND[c][0] for c in cond], body, [COND[c][1] for c in cond], lab)
        axs[row, 1].set_title(f"{world} world — EMOTION: body-state behaviour", loc="left")
    fig.suptitle("P3 — a double dissociation (the pattern of Bechara et al. 1995), parallel child, weights frozen\n"
                 "memory off: the one-burn knowledge is lost, body-state behaviour stays.  emotion off: ~95 % of the knowledge stays,\n"
                 "body-state behaviour is lost.  (never-seen hazard; dots = 4 seeds)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{out}/fig2_double_dissociation.png", dpi=150); plt.close(fig)

    # 3. one burn: live vs memory frozen, every arm (stable)
    fig, ax = plt.subplots(figsize=(9, 4))
    arms = ["plain", "plaingut", "parallel", "serial"]; x = np.arange(len(arms))
    for j, (c, dx) in enumerate((("live", -0.18), ("tables_frozen", 0.18))):
        for i, arm in enumerate(arms):
            v = np.array([p["BURN"][c]["contacts_after_first_per_env"] for p in probes(R, f"pem_{arm}_stable")])
            ax.bar(i + dx, v.mean(), width=0.34, color=COND[c][1], alpha=0.85, edgecolor=SURF, linewidth=2,
                   label=COND[c][0] if i == 0 else None)
            ax.scatter(np.full(len(v), i + dx), v, s=14, color=INK, zorder=3)
            ax.annotate(f"{v.mean():.1f}", (i + dx, v.max()), textcoords="offset points", xytext=(0, 7), ha="center",
                        fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([ARM[a][0] for a in arms], fontsize=9)
    ax.set_ylabel("repeat burns per env after the first"); ax.legend(loc="upper right"); ax.set_ylim(0, 8.2)
    ax.set_title("P2 — one burn is enough: with weights frozen, only an agent with memory\n"
                 "stops touching a never-seen hazard (plain PPO has nothing to remember with)", loc="left")
    fig.tight_layout(); fig.savefig(f"{out}/fig3_one_burn.png", dpi=150); plt.close(fig)

    # 4. emotion tells memory: inversion recovery and poison over-generalisation (flip world)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[3, 2]))
    A = [p["ADAPT"] for p in probes(R, "pem_parallel_flip")]
    cs = [("live", "intact", "#2a78d6"), ("live_emoff", "emotion→memory\nlink cut", "#eda100"),
          ("live_zlesion", "emotion off", "#1baf7a"), ("frozen", "memory off", "#eb6834")]
    bars(axs[0], [c[1] for c in cs], [[a[c[0]]["L_late"] - a["sham_live"]["L_late"] for a in A] for c in cs],
         [c[2] for c in cs], "recovery vs sham (level, late)")
    axs[0].set_title("P4 — after a hidden inversion (hazards feed, food injures),\nweights frozen: recovery needs memory, emotion and the link", loc="left")
    bars(axs[1], ["link on", "link cut"], [[a["poison_live"]["haz_step_late"] for a in A], [a["poison_live_emoff"]["haz_step_late"] for a in A]],
         ["#2a78d6", "#eda100"], "steps onto hazards after poison", fmt="{:.3f}")
    axs[1].set_title("P4b — doubt spreads: after only FOOD changes,\nthe link makes the child re-check hazards too", loc="left")
    fig.tight_layout(); fig.savefig(f"{out}/fig4_emotion_tells_memory.png", dpi=150); plt.close(fig)
    print("figures ->", out, sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
