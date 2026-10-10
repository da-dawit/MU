"""Figures for MU on CausalWorld (OBS 5.85-5.90).

  python scripts/make_figures_cw.py [--push results/cw_mu2] [--pick results/cw_pick] [--out figures/causalworld]

1. <task>_protocols.png: mean last fractional success per CausalWorld protocol, MU vs the paper's agents (bars read from
   the paper's Fig. 5/10 vector data: results/external/causalworld_fig10_bar_values.csv). MU: mean with a 95% bootstrap
   interval over episodes; published: mean ± std over their 5 seeds, as in their figure.
2. <task>_learning.png: fractional success against hours of robot experience (log scale). MU: its tracking worlds (space A,
   random and own body) after each round. Published: the paper's Fig. 4 training curves (their training distribution:
   c0 = the default world only, c1 = random goals), steps x 0.012 s.
"""
from __future__ import annotations

import argparse, csv, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7d6bd6", "#52514e", "#8fb9e8"]
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "font.size": 9, "legend.frameon": False})
PROTOCOLS = [f"P{i}" for i in range(12)]
LABEL = {"P0": "default", "P1": "mass A", "P2": "mass B", "P3": "size A", "P4": "cube pos A", "P5": "goal pos A",
         "P6": "positions B", "P7": "pos+mass A", "P8": "pos+mass B", "P9": "+friction B", "P10": "all A", "P11": "all B"}
SHOW = {"pushing": [("SAC", "2", "SAC, full randomization (best generalist)"), ("PPO", "1", "PPO, random goals"),
                    ("SAC", "0", "SAC, default world only (specialist)")],
        "picking": [("PPO", "1", "PPO, random goals (best generalist)"), ("SAC", "1", "SAC, random goals"),
                    ("SAC", "2", "SAC, full randomization")]}


def published(task):
    out = {}
    for r in csv.DictReader(open("results/external/causalworld_fig10_bar_values.csv")):
        if r["task"] == task:
            out.setdefault((r["algorithm"], r["curriculum"]), {})[r["protocol_label_in_paper"]] = (
                float(r["mean_last_fractional_success"]), float(r["std_over_5_seeds"] or 0))
    return out


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float); m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def protocols_fig(task, res, out):
    pub = published(task); series = [("MU (ours): no reward, learns by playing, acts by imagination", None)]
    series += [(lab, (alg, cur)) for alg, cur, lab in SHOW[task]]
    fig, ax = plt.subplots(figsize=(11, 4.0)); bw = 0.8 / len(series); x = np.arange(len(PROTOCOLS))
    for i, (lab, key) in enumerate(series):
        if key is None:
            st = [boot(res["MU"][p]["last"]) for p in PROTOCOLS]
            v = np.array([s[0] for s in st]); lo = v - np.array([s[1] for s in st]); hi = np.array([s[2] for s in st]) - v
        else:
            v = np.array([pub[key].get(p, (np.nan, 0))[0] for p in PROTOCOLS]); sd = np.array([pub[key].get(p, (0, 0))[1] for p in PROTOCOLS])
            lo, hi = np.minimum(sd, v), np.minimum(sd, 1 - v)
        ax.bar(x + (i - (len(series) - 1) / 2) * bw, v, width=bw * 0.92, color=PAL[i], label=lab, edgecolor=SURF, linewidth=1)
        ax.errorbar(x + (i - (len(series) - 1) / 2) * bw, v, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{p}\n" + (LABEL[p].replace(" ", "\n", 1) if len(LABEL[p]) > 9 else LABEL[p]) for p in PROTOCOLS], fontsize=8)
    for i, p in enumerate(PROTOCOLS):
        if p in ("P2", "P6", "P8", "P9", "P11"):
            ax.axvspan(i - 0.45, i + 0.45, color=INK2, alpha=0.04, linewidth=0)
    ax.set_ylim(0, 1.08); ax.set_ylabel("fractional success (last step)")
    ax.set_title(f"CausalWorld {task}: its own 12 evaluation protocols (shaded = space B, never seen in training)", loc="left", fontsize=10)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout(); fig.savefig(os.path.join(out, f"{task}_protocols.png"), dpi=200); plt.close(fig)


def learning_fig(task, hist, out):
    curves = json.load(open("results/external/causalworld_fig4_training_curves.json"))
    name = {"pushing": "Pushing", "picking": "Picking"}[task]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    hrs = np.array([h["data"] for h in hist]) * 0.04 / 3600
    ax.plot(hrs, [h["track_last"] for h in hist], color=PAL[0], marker="o", markersize=4, linewidth=2,
            label="MU (ours), random space-A worlds")
    for j, (key, lab) in enumerate([(f"{name}|c0|SAC", "SAC, default world only"), (f"{name}|c1|SAC", "SAC, random goals"),
                                    (f"{name}|c0|PPO", "PPO, default world only"), (f"{name}|c1|PPO", "PPO, random goals")]):
        if key in curves:
            c = np.array(curves[key]); ax.plot(c[:, 0] * 0.012 / 3600, c[:, 1], color=PAL[1 + j], linewidth=1.2, alpha=0.9, label=lab)
    ax.set_xscale("log"); ax.set_xlabel("hours of robot experience (log)"); ax.set_ylabel("fractional success")
    ax.set_ylim(0, 1.02); ax.set_title(f"CausalWorld {task}: learning efficiency", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(out, f"{task}_learning.png"), dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", default="results/cw_mu2")
    ap.add_argument("--pick", default="results/cw_pick")
    ap.add_argument("--out", default="figures/causalworld")
    ap.add_argument("--arms_glob", default="cw_v22_*")
    ap.add_argument("--life", default="", help="one life learning both tasks (cw_life.py, OBS 5.109): its folder, with "
                    "protocols_<task>.json and history.json; replaces --push and --pick")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for task, d in (("pushing", a.push), ("picking", a.pick)):
        res, hist = {}, None
        if a.life:                                      # experience counts the whole life, both tasks
            f, h = os.path.join(a.life, f"protocols_{task}.json"), os.path.join(a.life, "history.json")
            res = json.load(open(f)) if os.path.exists(f) else {}
            hist = [r for r in json.load(open(h)) if r.get("task") == task] if os.path.exists(h) else None
        else:
            for dd in [d] + (sorted(glob.glob(os.path.join(os.path.dirname(d.rstrip("/")) or ".", a.arms_glob))) if task == "pushing" else []):
                if os.path.exists(os.path.join(dd, "protocols.json")):
                    res.update(json.load(open(os.path.join(dd, "protocols.json"))))
            if os.path.exists(os.path.join(d, "history.json")):
                hist = json.load(open(os.path.join(d, "history.json")))
        if "MU" in res and all(p in res["MU"] for p in PROTOCOLS):
            protocols_fig(task, res, a.out)
        if hist:
            learning_fig(task, hist, a.out)
    print("figures in", a.out)


if __name__ == "__main__":
    main()
