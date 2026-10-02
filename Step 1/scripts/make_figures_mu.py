"""Figures for the MU batch (ADR-E48/E49) -> igen_emergent/figures/mu/. Reads only small result files.

  python "Step 1/scripts/make_figures_mu.py" [--und "Step 1/results/und_remote/und"] [--pem "Step 1/results/pem_remote/pem/runs"]

MU-1 (grid):  mu1_level, mu1_life, mu1_transfer, mu1_dissociation
MU-Bench:     mubench_firsttry, mubench_families, mubench_experience, mubench_heft
Each figure is skipped if its data is missing. Palette and style as make_figures_pem.py.
"""
import argparse, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7d6bd6", "#52514e"]
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "font.size": 10, "axes.titlesize": 11, "legend.frameon": False, "lines.linewidth": 2})
MU_VAR = {"full": "MU-1", "nojump": "no jump", "noanalogy": "no analogy", "nolink": "no emotion→memory"}
MU_TICK = {"full": "MU-1", "nojump": "no\njump", "noanalogy": "no\nanalogy", "nolink": "no emotion\n→memory"}
AG = {"mu2": "MU-2", "visual": "visual analogy\n(= MU-2, no heft)", "pg": "PG-bandit (RL)", "rl2": "RL² (meta-RL)",
      "oracle": "oracle", "fixed10": "fixed 10 N"}


def load_mu1(und):
    out = {}
    for f in glob.glob(f"{und}/mu/mu_*_*/mu_seed*.json"):
        r = json.load(open(f)); out.setdefault((r["variant"], r["world"]), []).append(r)
    return out


def load_mubench(und):
    runs = {}
    for f in sorted(glob.glob(f"{und}/mubench/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            runs.setdefault(a, []).extend(lst)
    return runs


def ppo(pem, arm):
    return [json.load(open(f))["deployed"]["level"] for f in sorted(glob.glob(f"{pem}/{arm}/vanilla_seed?.json"))]


def und_probe(und, arm):
    return [json.load(open(f)) for f in sorted(glob.glob(f"{und}/probed/{arm}/vanilla_seed?_und.json"))]


def dots(ax, i, v, c, label=True):
    v = np.asarray(v, float)
    ax.scatter(np.full(len(v), i) + np.linspace(-0.08, 0.08, len(v)), v, s=26, color=c, zorder=3, edgecolor=SURF)
    ax.hlines(v.mean(), i - 0.28, i + 0.28, color=c, linewidth=3)
    if label:
        ax.annotate(f"{v.mean():+.3f}", (i, v.max()), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9,
                    fontweight="bold")


def fig_mu1(mu1, pem, und, out):
    if not mu1:
        return
    # 1. zero training vs PPO
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, world in zip(axs, ("stable", "flip")):
        entries = [(MU_TICK[v], [r["deployed"]["level"] for r in mu1[(v, world)]], PAL[i]) for i, v in enumerate(MU_VAR) if (v, world) in mu1]
        entries += [("PPO\n(4.9M steps)", ppo(pem, f"pem_plain_{world}"), PAL[6]),
                    ("PPO-trained\nparallel", ppo(pem, f"pem_parallel_{world}"), PAL[5])]
        entries = [e for e in entries if e[1]]
        for i, (lab, v, c) in enumerate(entries):
            dots(ax, i, v, c)
        ax.set_xticks(range(len(entries))); ax.set_xticklabels([e[0] for e in entries], fontsize=8.5)
        lo, hi = min(min(e[1]) for e in entries), max(max(e[1]) for e in entries)
        ax.set_xlim(-0.6, len(entries) - 0.4); ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.12 * (hi - lo))
        ax.set_ylabel("level at deployment (higher is better)")
        ax.set_title(f"{world} world" + (": hidden meaning flips" if world == "flip" else ""), loc="left")
    fig.suptitle("MU-1 with ZERO training — no network, no reward function, no gradient — beats PPO trained on ~4.9 M steps\n"
                 "(256 envs, 4 seeds each; dots = seeds, bar = mean)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{out}/mu1_level.png", dpi=150); plt.close(fig)
    # 2. one life
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, world in zip(axs, ("stable", "flip")):
        for i, v in enumerate(MU_VAR):
            if (v, world) in mu1:
                c = np.array([r["curves"][0]["perf"] for r in mu1[(v, world)]])
                ax.plot(np.arange(1, c.shape[1] + 1), c.mean(0), color=PAL[i], label=MU_VAR[v], linewidth=1.6)
        lv = ppo(pem, f"pem_plain_{world}")
        if lv:
            ax.axhline(np.mean(lv), color=PAL[6], linestyle="--", linewidth=1.5, label="PPO after its training")
        ax.set_xlabel("rollouts lived (128 steps each) — no training phase"); ax.set_ylabel("level (sampled actions)")
        ax.set_title(f"{world} world", loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("One life from the first step: MU-1 reaches the trained PPO's level within ~10 rollouts (stable) or at once (flip),\n"
                 "and keeps improving by living — memory, analogy, emotion; 4 seeds", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{out}/mu1_life.png", dpi=150); plt.close(fig)
    # 3. transfer (IDEA §1a): MU-1 vs the trained children, recolour and relabel, visit 2
    rs = [r for r in mu1.get(("full", "stable"), []) if "probes" in r]
    if rs:
        kinds = [("recolor", "recolour: food looks like hazard…"), ("action_perm", "relabel: actions permuted")]
        agents = [("MU-1 (no training)", [r["probes"]["TRANSFER"] for r in rs], PAL[0])]
        for arm, lab, c in (("pem_plain_stable", "PPO", PAL[6]), ("pem_parallel_stable", "PPO-trained parallel", PAL[5]),
                            ("pem_serial_stable", "PPO-trained, felt perception", PAL[3])):
            P = [p["TRANSFER"] for p in und_probe(und, arm)]
            if P:
                agents.append((lab, P, c))
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
        for ax, (k, title) in zip(axs, kinds):
            for i, (lab, P, c) in enumerate(agents):
                v1 = [p[f"{k}_live"]["life_ratio1"] for p in P]; v2 = [p[f"{k}_live"]["life_ratio2"] for p in P]
                ax.bar(i - 0.18, np.mean(v1), width=0.34, color=c, alpha=0.45, edgecolor=SURF, linewidth=1.5)
                ax.bar(i + 0.18, np.mean(v2), width=0.34, color=c, alpha=0.95, edgecolor=SURF, linewidth=1.5)
                ax.annotate(f"{np.mean(v2):.2f}", (i + 0.18, np.mean(v2)), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
            ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle=":")
            ax.set_xticks(range(len(agents))); ax.set_xticklabels([a[0] for a in agents], rotation=20, ha="right", fontsize=8.5)
            ax.set_title(title, loc="left"); ax.set_ylim(0, 1.12)
        axs[0].set_ylabel("life vs the normal world\n(1 = fully transferred)")
        from matplotlib.patches import Patch
        fig.legend([Patch(color=INK2, alpha=0.45), Patch(color=INK2, alpha=0.95)], ["visit 1 (first time)", "visit 2 (number shown)"],
                   loc="upper right", ncol=2, fontsize=9)
        fig.suptitle("Understanding as transfer (IDEA §1a): same rules, new surface, weights frozen —\n"
                     "MU-1 re-grounds by the second visit; 4 seeds", fontsize=11, x=0.01, ha="left")
        fig.tight_layout(); fig.savefig(f"{out}/mu1_transfer.png", dpi=150); plt.close(fig)
        # 4. dissociation
        conds = [("live", "intact"), ("tables_frozen", "memory off"), ("zlesion", "emotion off"), ("both_off", "both off")]
        B = lambda r, c, k: r["probes"]["BURN"][c].get(k, np.nan)
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
        for i, (c, lab) in enumerate(conds):
            dots(axs[0], i, [B(r, c, "contacts_after_first_per_env") for r in rs], PAL[i], label=False)
            dots(axs[1], i, [B(r, c, "food_hungry") - B(r, c, "food_sated") for r in rs], PAL[i], label=False)
            dots(axs[2], i, [B(r, c, "rest_injured") - B(r, c, "rest_healthy") for r in rs], PAL[i], label=False)
        for ax, yl, t in ((axs[0], "repeat burns per env", "MEMORY: one-burn learning (lower = learned)"),
                          (axs[1], "food approach: hungry − sated", "EMOTION: eats more when hungry"),
                          (axs[2], "rest: injured − healthy", "EMOTION: rests when hurt")):
            ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in conds], fontsize=9); ax.set_ylabel(yl); ax.set_title(t, loc="left")
            ax.axhline(0, color=INK2, linewidth=0.8)
        fig.suptitle("MU-1: memory and emotion each lesioned alone (never-seen hazard, stable world, 4 seeds)", fontsize=11, x=0.01, ha="left")
        fig.tight_layout(); fig.savefig(f"{out}/mu1_dissociation.png", dpi=150); plt.close(fig)


def fig_mubench(runs, out):
    if not runs:
        return
    agents = [a for a in AG if a in runs]
    streams = [("familiar", "familiar families"), ("lookalike_jars", "LOOK-ALIKE jars (M7)"), ("novel", "never-seen families")]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, (st, lab) in zip(axs, streams):
        for i, a in enumerate(agents):
            ft = [x[st]["first_try_held"] for x in runs[a]]; su = [x[st]["success"] for x in runs[a]]
            ax.bar(i, np.mean(ft), width=0.62, color=PAL[i % len(PAL)], alpha=0.85, edgecolor=SURF, linewidth=2)
            ax.scatter(np.full(len(ft), i) + np.linspace(-0.12, 0.12, len(ft)), ft, s=10, color=INK, zorder=3)
            ax.scatter([i], [np.mean(su)], marker="_", s=420, color=INK, linewidths=2.5, zorder=4)
            ax.text(i, 1.09, f"{np.mean(ft):.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold")
        ax.set_xticks(range(len(agents))); ax.set_xticklabels([AG[a] for a in agents], rotation=35, ha="right", fontsize=8.5)
        ax.set_title(lab, loc="left", pad=14); ax.set_ylim(0, 1.15); ax.set_yticks(np.arange(0, 1.01, 0.2))
    axs[0].set_ylabel("held on the FIRST real try (bar, number)\neventually held (black tick)")
    fig.suptitle("MU-Bench (MuJoCo, 10 seeds): MU-2 lives ~60 objects and trains nothing; the RL baselines train on 3,000 objects, then freeze.\n"
                 "Dots = seeds. MU-2 without the heft chose exactly as visual analogy on all 900 test objects, so one bar shows both.",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{out}/mubench_firsttry.png", dpi=150); plt.close(fig)
    rows = lambda a: [r for x in runs[a] for st, _ in streams for r in x.get(f"{st}_rows", [])]
    seen = {r["family"] for a in agents for r in rows(a)}
    fams = [f for f in ("egg", "brick", "soap", "pan", "sponge", "jar_full", "jar_glass", "tomato", "dumbbell") if f in seen]
    fams += sorted(seen - set(fams))
    if fams:
        M = np.full((len(agents), len(fams)), np.nan); Bk = np.full_like(M, np.nan)
        for i, a in enumerate(agents):
            rr = rows(a)
            for j, f in enumerate(fams):
                sel = [r for r in rr if r["family"] == f]
                if sel:
                    M[i, j] = np.mean([r["first_try"] == "held" for r in sel]); Bk[i, j] = np.mean([r["broke"] for r in sel])
        fig, ax = plt.subplots(figsize=(1.25 * len(fams) + 3, 0.55 * len(agents) + 2))
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(len(agents)):
            for j in range(len(fams)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}" + (f"\nbroke {Bk[i, j]:.2f}" if Bk[i, j] > 0.005 else ""), ha="center",
                            va="center", fontsize=7.5, color="white" if M[i, j] > 0.6 else INK)
        for x in (4.5, 6.5):
            ax.axvline(x, color=SURF, linewidth=4)
        ax.set_xticks(range(len(fams))); ax.set_xticklabels(fams, rotation=30, ha="right"); ax.set_yticks(range(len(agents)))
        ax.set_yticklabels([AG[a] for a in agents]); ax.grid(False)
        ax.set_title("Where each agent fails: first-try success by family (and break rate, where any) — familiar | look-alike jars | never-seen",
                     loc="left", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.03, label="held on the first real try"); fig.tight_layout(); fig.savefig(f"{out}/mubench_families.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, a in enumerate(("pg", "rl2")):
        if a in runs and runs[a][0].get("train_curve"):
            c = np.array([x["train_curve"] for x in runs[a]]).mean(0)
            ax.plot(100 * (np.arange(len(c)) + 1), c, color=PAL[3 + i], label=f"{AG[a]}: training (gradient descent)")
    if "mu2" in runs and runs["mu2"][0].get("dev_rows"):
        s = np.array([[r["success"] for r in x["dev_rows"]] for x in runs["mu2"]]).mean(0)
        k = 10; roll = np.convolve(s, np.ones(k) / k, mode="valid")
        ax.plot(np.arange(k, len(s) + 1), roll, color=PAL[0], label="MU-2: living (no training)")
    ax.set_xscale("log"); ax.set_xlabel("objects experienced (log scale)"); ax.set_ylabel("success rate"); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8); ax.set_title("How much experience it takes: MU-2 within tens of objects, RL over thousands", loc="left")
    fig.tight_layout(); fig.savefig(f"{out}/mubench_experience.png", dpi=150); plt.close(fig)
    if "mu2" in runs:
        rr = rows("mu2")
        fams = sorted({r["family"] for r in rr})
        if fams:
            order = [f for f in ("egg", "brick", "soap", "pan", "sponge", "jar_full", "jar_glass", "tomato", "dumbbell") if f in fams]
            fams = order + sorted(set(fams) - set(order))
            rate = [np.mean([r["probes"] > 0 for r in rr if r["family"] == f]) for f in fams]
            fig, ax = plt.subplots(figsize=(1.0 * len(fams) + 3, 3.8))
            ax.bar(range(len(fams)), rate, color=[PAL[1] if f.startswith("jar") else PAL[0] for f in fams], width=0.6, edgecolor=SURF, linewidth=2)
            for j, v in enumerate(rate):
                ax.annotate(f"{v:.2f}", (j, v), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
            ax.set_xticks(range(len(fams))); ax.set_xticklabels(fams, rotation=30, ha="right"); ax.set_ylim(0, 1.1)
            ax.set_ylabel("fraction hefted before the first grasp")
            ax.set_title("Knowing what it does not know: MU-2 feels first when looks contradict experience (orange)", loc="left")
            fig.tight_layout(); fig.savefig(f"{out}/mubench_heft.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--und", default=os.path.join(ROOT, "Step 1/results/und_remote/und"))
    ap.add_argument("--pem", default=os.path.join(ROOT, "Step 1/results/pem_remote/pem/runs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "figures", "mu"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    fig_mu1(load_mu1(a.und), a.pem, a.und, a.out)
    fig_mubench(load_mubench(a.und), a.out)
    print("figures ->", a.out, sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
