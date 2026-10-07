"""What MU-2 knows after one short life -> igen_emergent/figures/mind/mu2_concepts.png

  python "Step 1/scripts/make_figures_mind.py" [--seed 101]

MU-2 v2.3 lives its development life and the test streams (as in MU-Bench). Afterwards we read out its CONCEPTS: the kinds
it formed by itself, what each looks like, how heavy it felt, and what MU believes about holding and breaking at each grip
force. The true families (never shown to MU) are used only to label how pure each concept is.
"""
from __future__ import annotations

import argparse, collections, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import step1.mubench.env as E                                                  # noqa: E402
from step1.mubench.mu2_v2 import MU2v23, MU2v2, FORCES                         # noqa: E402
from run_mubench import run_stream                                             # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "font.size": 9, "axes.edgecolor": INK2})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=101); a = ap.parse_args()
    out = ROOT / "figures" / "mind"; out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    dev = [E.sample_object(E.FAMILIES[i], rng) for i in rng.integers(0, len(E.FAMILIES), 60)]
    known = [f for f in E.FAMILIES if not f.name.startswith("jar")]; jars = [f for f in E.FAMILIES if f.name.startswith("jar")]
    fam_t = [E.sample_object(known[i], rng) for i in rng.integers(0, len(known), 30)]
    jar_t = [E.sample_object(jars[i], rng) for i in rng.integers(0, len(jars), 30)]
    nov_t = [E.sample_object(E.NOVEL[i], rng) for i in rng.integers(0, len(E.NOVEL), 30)]
    env = E.MUBenchEnv(a.seed); ag = MU2v23(seed=a.seed)
    members = collections.defaultdict(collections.Counter); current = {}
    base_end = ag.end_object

    def end_object(success, attempts, probes):                  # record which concept each object joined (for labels only)
        before = [k.n for k in ag.kinds]
        base_end(success, attempts, probes)
        after = [k.n for k in ag.kinds]
        joined = next((i for i, (x, y) in enumerate(zip(before + [0] * (len(after) - len(before)), after)) if y > x), None)
        if joined is not None:
            members[joined][current["family"]] += 1
    ag.end_object = end_object
    orig_start = ag.start_object
    stream = dev + fam_t + jar_t + nov_t
    it = iter(stream)

    def start_object(app):
        current["family"] = next(it).family
        orig_start(app)
    ag.start_object = start_object
    run_stream(ag, env, stream, 4)
    kinds = sorted(range(len(ag.kinds)), key=lambda i: -ag.kinds[i].n)
    kinds = [i for i in kinds if ag.kinds[i].n >= 2]
    fig = plt.figure(figsize=(12, 1.05 * len(kinds) + 1.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 12); ax.set_ylim(-0.2, len(kinds) + 1.1); ax.axis("off")
    ax.text(0.2, len(kinds) + 0.75, f"What MU-2 knows after one life of {len(stream)} objects (no training): the concepts it formed by itself",
            fontsize=12, fontweight="bold")
    ax.text(0.2, len(kinds) + 0.42, "Each row is one concept. MU never sees family names; the grey label shows which true families ended up in it.",
            fontsize=8.5, color=INK2)
    ax.text(0.2, len(kinds) + 0.2, "Bars: MU's belief that a grip of that force HOLDS it (green) or BREAKS it (red). "
            "Hatched '?' = never tried: MU knows that it does not know.", fontsize=8.5, color=INK2)
    for col, F in enumerate(FORCES):
        ax.text(6.3 + col * 0.78, len(kinds) - 0.05, f"{F:g} N", ha="center", fontsize=8, color=INK2)
    for row, i in enumerate(kinds):
        k = ag.kinds[i]; y = len(kinds) - 1 - row
        rgb = np.clip(k.app[2:5], 0, 1); cyl = k.app[1] > 0.5
        ax.add_patch(FancyBboxPatch((0.25, y + 0.15), 0.55, 0.6, boxstyle="round,pad=0.02,rounding_size=0.25" if cyl else "round,pad=0.02,rounding_size=0.03",
                                    facecolor=rgb, edgecolor=INK2, linewidth=0.8))
        fams = ", ".join(f"{f} {c}" for f, c in members[i].most_common(3))
        load = "?" if k.load is None else f"{k.load:.2f} kg"
        air = k.air[0] / k.air.sum()
        ax.text(1.0, y + 0.58, f"concept {row + 1}: {k.n} objects, felt weight {load}", fontsize=9.5, fontweight="bold")
        ax.text(1.0, y + 0.22, f"gentle heft lifts it: {air:.0%}   ·   true families inside: {fams}", fontsize=8.5, color=INK2)
        ph = np.maximum.accumulate(k.ah / (k.ah + k.bh)); pb = np.maximum.accumulate(k.ab / (k.ab + k.bb))
        ev_h = k.ah + k.bh - 1.0; ev_b = k.ab + k.bb - 1.0                 # evidence beyond the prior at each force
        for col in range(len(FORCES)):
            x0 = 6.3 + col * 0.78
            for dx, p_, ev, c in ((-0.3, ph[col], ev_h[col], "#1baf7a"), (0.03, pb[col], ev_b[col], "#d1323c")):
                if ev < 0.5:                                                  # never tried: MU knows it does not know
                    ax.add_patch(plt.Rectangle((x0 + dx, y + 0.12), 0.27, 0.7, facecolor="none", edgecolor="#b5b3ae",
                                               hatch="///", linewidth=0.6))
                    ax.text(x0 + dx + 0.135, y + 0.42, "?", ha="center", fontsize=10, color="#8a8780")
                else:
                    ax.add_patch(plt.Rectangle((x0 + dx, y + 0.12), 0.27, 0.7 * p_, color=c, alpha=0.85))
            ax.plot([x0 - 0.33, x0 + 0.33], [y + 0.12, y + 0.12], color=INK2, linewidth=0.6)
    fig.savefig(out / "mu2_concepts.png", dpi=150); plt.close(fig)
    # how well the concepts match the true families (purity), as a number for the text
    tot = sum(sum(c.values()) for c in members.values()); pure = sum(max(c.values()) for c in members.values() if c)
    print(f"{len(ag.kinds)} concepts ({len(kinds)} with >= 2 objects); purity vs true families {pure / tot:.2f} -> {out / 'mu2_concepts.png'}")


if __name__ == "__main__":
    main()
