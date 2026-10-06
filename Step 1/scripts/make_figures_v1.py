"""Figures for the v1 batch (OBS 5.50/5.51) -> igen_emergent/figures/v1/. Reads only small result files.

  python "Step 1/scripts/make_figures_v1.py" [--v1 "Step 1/results/v1_remote/v1"] [--version v1|v2]
  (--version v2 reads results/v2_remote/v2 and makes MU-2 v2 the main agent; figures go to figures/<version>/)

MU-Bench (physics v1, fresh seeds 10-19):
  v1_main        first-try (bar, seed dots), eventual success (tick) and breaks (red) per stream, main agents
  v1_score       the RL objective (success - 0.05 attempts - 0.03 hefts) per stream, with bootstrap 95% CIs
  v1_experience  RL² / PG trained on 60, 300, 3000 objects vs MU-2, which trains on nothing (lives 60 objects)
  v1_fear        the fear dial: breaks vs attempts for no fear -> fear 0.75 -> fear 0.9, per stream
  v1_ablation    MU-2 v1 against itself without fear, without the essence route, without the heft, and v0
MU-1 (fresh seeds 4-7):
  v1_m2          M2 split: first approach to a never-seen hazard with vs without analogy, when hazards move / stand still
Each figure is skipped if its data is missing. Palette and style as make_figures_mu.py.
"""
import argparse, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
INK, INK2, GRID, SURF, BAD = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb", "#d1323c"
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7d6bd6", "#52514e", "#8fb9e8"]
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "font.size": 10, "axes.titlesize": 11, "legend.frameon": False, "lines.linewidth": 2})
STREAMS = [("familiar", "familiar families"), ("lookalike_jars", "LOOK-ALIKE jars (M7)"), ("novel", "never-seen families")]
MAIN = {"mu2": ("MU-2 v1", PAL[0]), "mu2_v0": ("MU-2 v0", PAL[7]), "visual": ("visual analogy", PAL[1]),
        "ladder": ("ladder\n(gentle, then double)", PAL[2]), "rl2": ("RL² (3,000 obj.)", PAL[3]),
        "rl2@60": ("RL² (60 obj.)", PAL[4]), "oracle": ("oracle", PAL[5])}
ABL = {"mu2": "MU-2 v1", "mu2_nofear": "no fear", "mu2_noessence": "no essence\nroute", "mu2_noprobe": "no heft",
       "mu2_v0": "v0"}
score = lambda m: m["success"] - 0.05 * m["attempts"] - 0.03 * m["probes"]
MAIN_V2 = {"mu2v2": ("MU-2 v2\n(concepts)", PAL[0]), "mu2": ("MU-2 v1", PAL[7]), "visual2": ("visual analogy", PAL[1]),
           "ladder": ("ladder\n(gentle, then double)", PAL[2]), "rl2": ("RL² (3,000 obj.)", PAL[3]),
           "rl2@60": ("RL² (60 obj.)", PAL[4]), "oracle": ("oracle", PAL[5])}
ABL_V2 = {"mu2v2": "MU-2 v2", "mu2v2_nofear": "no fear", "mu2v2_noessence": "no essence\nroute", "mu2v2_noprobe": "no heft",
          "mu2": "v1 (no\nconcepts)"}
MAIN_V22 = {"mu2v22": ("MU-2 v2.2", PAL[0]), "mu2v2": ("MU-2 v2", PAL[7]), "visual22": ("visual analogy", PAL[1]),
            "ladder": ("ladder\n(gentle, then double)", PAL[2]), "rl2": ("RL² (3,000 obj.)", PAL[3]),
            "varibad": ("VariBAD (3,000 obj.)", PAL[5]), "ppo": ("PPO (3,000 obj.)", "#b0412f"), "td3": ("TD3 (3,000 obj.)", PAL[4]),
            "rl2@60": ("RL² (60 obj.)", "#f3c76a"), "oracle": ("oracle", INK)}
ABL_V22 = {"mu2v22": "MU-2 v2.2", "mu2v22_noprobe": "no heft", "visual22": "looks only", "mu2v2": "v2 (feel-first\nover kinds)",
           "mu2": "v1 (no\nconcepts)"}
MAIN_V23 = {"mu2v23": ("MU-2 v2.3", PAL[0]), "mu2v22": ("MU-2 v2.2", PAL[7]), "visual23": ("visual analogy", PAL[1]),
            "ladder": ("ladder\n(gentle, then double)", PAL[2]), "rl2": ("RL² (3,000 obj.)", PAL[3]),
            "varibad": ("VariBAD (3,000 obj.)", PAL[5]), "ppo": ("PPO (3,000 obj.)", "#b0412f"), "td3": ("TD3 (3,000 obj.)", PAL[4]),
            "rl2@60": ("RL² (60 obj.)", "#f3c76a"), "oracle": ("oracle", INK)}
ABL_V23 = {"mu2v23": "MU-2 v2.3", "mu2v23_noprobe": "no heft", "visual23": "looks only", "mu2v22": "v2.2 (grip\nfrom concepts)"}
ME, PFX = "mu2", "v1"                         # the main MU agent and the figure prefix (set by --version)


def boot(x, n=2000):
    rng = np.random.default_rng(0); x = np.asarray(x, float)
    s = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(s, 2.5), np.percentile(s, 97.5)


def load_mubench(root):
    runs = {}
    for f in sorted(glob.glob(f"{root}/mubench/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            runs.setdefault(a, []).extend(lst)
    return runs


def fig_main(runs, out):
    agents = [a for a in MAIN if a in runs]
    if not agents:
        return
    fig, axs = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, (st, lab) in zip(axs, STREAMS):
        for i, a in enumerate(agents):
            name, c = MAIN[a]
            ft = [x[st]["first_try_held"] for x in runs[a]]; su = [x[st]["success"] for x in runs[a]]
            br = [x[st]["broke"] for x in runs[a]]
            ax.bar(i, np.mean(ft), width=0.62, color=c, alpha=0.85, edgecolor=SURF, linewidth=2)
            ax.scatter(np.full(len(ft), i) + np.linspace(-0.12, 0.12, len(ft)), ft, s=10, color=INK, zorder=3)
            ax.scatter([i], [np.mean(su)], marker="_", s=420, color=INK, linewidths=2.5, zorder=4)
            ax.scatter([i], [np.mean(br)], marker="x", s=60, color=BAD, linewidths=2, zorder=5)
            ax.text(i, 1.09, f"{np.mean(ft):.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold")
        ax.set_xticks(range(len(agents))); ax.set_xticklabels([MAIN[a][0] for a in agents], rotation=35, ha="right", fontsize=8.5)
        ax.set_title(lab, loc="left", pad=14); ax.set_ylim(0, 1.15); ax.set_yticks(np.arange(0, 1.01, 0.2))
    axs[0].set_ylabel("held on the FIRST real try (bar, number)\neventually held (black tick) · broke (red ×)")
    n = len(next(iter(runs.values())))
    fig.suptitle(f"MU-Bench, physics v1, fresh seeds (n = {n}): {MAIN[ME][0].split(chr(10))[0]} lives ~60 objects and trains nothing; "
                 "RL² trains on 3,000 (or 60) objects, then freezes", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{out}/{PFX}_main.png", dpi=150); plt.close(fig)


def fig_score(runs, out):
    agents = [a for a in MAIN if a in runs]
    if not agents:
        return
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4), sharey=True)
    for ax, (st, lab) in zip(axs, STREAMS):
        for i, a in enumerate(agents):
            sc = [score(x[st]) for x in runs[a]]; lo, hi = boot(sc)
            ax.bar(i, np.mean(sc), width=0.62, color=MAIN[a][1], alpha=0.85, edgecolor=SURF, linewidth=2)
            ax.errorbar([i], [np.mean(sc)], yerr=[[np.mean(sc) - lo], [hi - np.mean(sc)]], color=INK, capsize=3, linewidth=1.2)
            ax.text(i, 1.04, f"{np.mean(sc):.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold")
        ax.set_xticks(range(len(agents))); ax.set_xticklabels([MAIN[a][0] for a in agents], rotation=35, ha="right", fontsize=8.5)
        ax.set_title(lab, loc="left", pad=12); ax.set_ylim(min(0, ax.get_ylim()[0]), 1.1); ax.axhline(0, color=INK2, linewidth=0.8)
    axs[0].set_ylabel("score = success − 0.05·attempts − 0.03·hefts\n(the return the RL baselines are trained on)")
    fig.suptitle("Judged by the RL baselines' own objective (bootstrap 95% CIs over seeds)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{out}/{PFX}_score.png", dpi=150); plt.close(fig)


def fig_experience(runs, out):
    fams = [("rl2", "RL²", PAL[3]), ("varibad", "VariBAD", PAL[5]), ("pg", "PG-bandit", PAL[4])]
    pts = {}
    for base, _, _ in fams:
        for a in runs:
            if a.split("@")[0] == base:
                n = int(a.split("@")[1]) if "@" in a else 3000
                pts.setdefault(base, []).append((n, a))
    if not pts:
        return
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, (st, lab) in zip(axs, STREAMS):
        for base, name, c in fams:
            if base not in pts:
                continue
            P = sorted(pts[base])
            x = [n for n, _ in P]; y = [np.mean([score(r[st]) for r in runs[a]]) for _, a in P]
            ax.plot(x, y, "o-", color=c, label=f"{name}: trained on N objects (gradient descent)")
        if ME in runs:
            m = np.mean([score(r[st]) for r in runs[ME]]); lo, hi = boot([score(r[st]) for r in runs[ME]])
            ax.axhspan(lo, hi, color=PAL[0], alpha=0.15, linewidth=0)
            ax.axhline(m, color=PAL[0], label=f"{MAIN[ME][0].split(chr(10))[0]}: trains on nothing (lives 60 objects)")
            ax.axvline(60, color=INK2, linestyle=":", linewidth=1)
        ax.set_xscale("log"); ax.set_xlabel("objects the RL agent trained on (log scale)"); ax.set_title(lab, loc="left")
    axs[0].set_ylabel("score (RL objective)"); axs[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Experience: what RL needs to reach MU-2 (dotted line = MU-2's own 60 objects of life)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{out}/{PFX}_experience.png", dpi=150); plt.close(fig)


def fig_fear(runs, out):
    dial = [(a, l) for a, l in ((ME.replace("mu2", "mu2_") + "nofear" if ME == "mu2" else ME + "_nofear", "no fear"),
                                ("mu2_fear75", "fear 0.75"), (ME, "fear 0.9")) if a in runs]
    if len(dial) < 2:
        return
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.0))
    for ax, (st, lab) in zip(axs, STREAMS):
        x = [np.mean([r[st]["attempts"] + r[st]["probes"] for r in runs[a]]) for a, _ in dial]
        y = [np.mean([r[st]["broke"] for r in runs[a]]) for a, _ in dial]
        ax.plot(x, y, "-", color=INK2, linewidth=1)
        for (a, l), xi, yi, c in zip(dial, x, y, (PAL[1], PAL[3], PAL[0])):
            ax.scatter([xi], [yi], s=70, color=c, zorder=3); ax.annotate(l, (xi, yi), xytext=(6, 4), textcoords="offset points", fontsize=9)
        ax.set_xlabel("actions per object (attempts + hefts)"); ax.set_title(lab, loc="left")
    axs[0].set_ylabel("break rate")
    fig.suptitle("The fear dial: fearing the irreversible trades breaks for a few more careful actions", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{out}/{PFX}_fear.png", dpi=150); plt.close(fig)


def fig_ablation(runs, out):
    agents = [a for a in ABL if a in runs]
    if len(agents) < 2:
        return
    fig, axs = plt.subplots(2, 3, figsize=(15, 6.4), sharex=True)
    for j, (st, lab) in enumerate(STREAMS):
        for i, a in enumerate(agents):
            ft = [x[st]["first_try_held"] for x in runs[a]]; br = [x[st]["broke"] for x in runs[a]]
            c = PAL[0] if a == ME else PAL[6]
            axs[0, j].bar(i, np.mean(ft), width=0.6, color=c, alpha=0.85, edgecolor=SURF, linewidth=2)
            axs[0, j].text(i, np.mean(ft) + 0.03, f"{np.mean(ft):.2f}", ha="center", fontsize=8)
            axs[1, j].bar(i, np.mean(br), width=0.6, color=BAD if a != ME else PAL[0], alpha=0.8, edgecolor=SURF, linewidth=2)
            axs[1, j].text(i, np.mean(br) + 0.005, f"{np.mean(br):.2f}", ha="center", fontsize=8)
        axs[0, j].set_title(lab, loc="left"); axs[0, j].set_ylim(0, 1.1)
        axs[1, j].set_xticks(range(len(agents))); axs[1, j].set_xticklabels([ABL[a] for a in agents], fontsize=8.5)
    axs[0, 0].set_ylabel("first-try held"); axs[1, 0].set_ylabel("break rate")
    fig.suptitle(f"What each part of {ABL[ME]} buys (each bar removes one part)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{out}/{PFX}_ablation.png", dpi=150); plt.close(fig)


def fig_m2(root, out):
    R = {}
    for f in glob.glob(f"{root}/mu/mu_*_*/mu_seed*.json"):
        r = json.load(open(f))
        if "M2" in r.get("probes", {}):
            R.setdefault((r["variant"], r["world"]), []).append(r)
    if not R:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for ax, world in zip(axs, ("stable", "flip")):
        for j, (k, lab) in enumerate((("haz1", "hazards MOVE\n(it resembles hazards)"), ("haz0", "hazards STAND STILL\n(it resembles food, walls too)"))):
            for d, (v, c) in enumerate((("full", PAL[0]), ("noanalogy", PAL[2]))):
                vals = [r["probes"]["M2"][k]["first_approach"] for r in R.get((v, world), [])]
                if not vals:
                    continue
                x = j + (d - 0.5) * 0.36
                ax.bar(x, np.mean(vals), width=0.34, color=c, alpha=0.85, edgecolor=SURF, linewidth=2,
                       label=("with analogy" if v == "full" else "without analogy") if j == 0 else None)
                ax.scatter(np.full(len(vals), x) + np.linspace(-0.06, 0.06, len(vals)), vals, s=12, color=INK, zorder=3)
        ax.set_xticks([0, 1]); ax.set_xticklabels([l for _, l in (("haz1", "hazards MOVE\n(it resembles hazards)"),
                                                                  ("haz0", "hazards STAND STILL\n(it resembles food, walls too)"))], fontsize=9)
        ax.set_title(f"{world} world", loc="left")
    axs[0].set_ylabel("first approach to a never-seen hazard\n(before any contact; lower = careful)"); axs[0].legend(fontsize=8)
    fig.suptitle("MU-1, M2 split by what the never-seen hazard resembles (fresh seeds)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{out}/{PFX}_m2.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default=None, help="results root (default: Step 1/results/<version>_remote/<version>)")
    ap.add_argument("--version", default="v1", choices=["v1", "v2", "v22", "v23"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    global MAIN, ABL, ME, PFX
    if a.version == "v2":
        MAIN, ABL, ME, PFX = MAIN_V2, ABL_V2, "mu2v2", "v2"
    if a.version == "v22":
        MAIN, ABL, ME, PFX = MAIN_V22, ABL_V22, "mu2v22", "v22"
    if a.version == "v23":
        MAIN, ABL, ME, PFX = MAIN_V23, ABL_V23, "mu2v23", "v23"
    a.v1 = a.v1 or os.path.join(ROOT, f"Step 1/results/{a.version}_remote/{a.version}")
    a.out = a.out or os.path.join(ROOT, "figures", a.version)
    os.makedirs(a.out, exist_ok=True)
    runs = load_mubench(a.v1)
    for f in (fig_main, fig_score, fig_experience, fig_fear, fig_ablation):
        f(runs, a.out)
    fig_m2(a.v1, a.out)
    print("figures ->", a.out, sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
