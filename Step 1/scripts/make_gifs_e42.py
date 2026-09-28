"""GIFs for OBS 5.30 -> igen_emergent/figures/e42/.

1. poison_side_by_side.gif : a child raised with a responsive caregiver vs plain PPO, the SAME world, all learning
   switched off; at step 256 food turns poisonous. Grid of one environment each + the batch-mean level over time.
2. infancy_crying.gif      : a newborn trained briefly with its caregiver (innate responsiveness), shown young:
   cries, tending, energy. Adult checkpoints cannot show infancy (their crying has faded after weaning).
"""
import argparse, os, sys, glob
import numpy as np, torch, yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import ListedColormap

HERE = os.path.dirname(os.path.abspath(__file__)); STEP1 = os.path.dirname(HERE); ROOT = os.path.dirname(STEP1)
sys.path.insert(0, STEP1)
from step1.config import WorldConfig                     # noqa: E402
from step1.world.batched import BatchedWorld             # noqa: E402
from step1.agent.child import ChildEmergent              # noqa: E402
from step1.agent.parent import Carer                     # noqa: E402

CMAP = ListedColormap(["#fcfcfb", "#8a8984", "#1baf7a", "#e34948", "#eda100", "#2a78d6"])
INK2, SURF = "#52514e", "#fcfcfb"
BLUE, PINK = "#2a78d6", "#e87ba4"


def grid(pl):
    """(5,G,G) planes -> cell codes: 0 empty, 1 wall, 2 food, 3 hazard, 4 novel, 5 agent"""
    g = np.zeros(pl.shape[1:], int)
    g[pl[3] > 0] = 1; g[pl[1] > 0] = 2; g[pl[2] > 0] = 3; g[pl[4] > 0] = 4; g[pl[0] > 0] = 5
    return g


def acfg_for(raw, arm):
    a = dict(raw["child"]); a["grounding"] = dict(a["grounding"]); a["actor"] = dict(a["actor"])
    if arm == "plain_ppo":
        a["grounding"].update(enabled=False, uncertainty=False); a["actor"]["sees_body"] = True
    else:
        a["grounding"].update(uncertainty=True, unc_mode="rel"); a["call"] = {"enabled": True, "cost": 0.03}
    return a


def poison_gif(runs_dir, out, seed=0, B=64, pre=2, post=4):
    raw = yaml.safe_load(open(os.path.join(STEP1, "configs", "step1.yaml")))
    wc = WorldConfig.from_yaml(os.path.join(STEP1, "configs", "step1.yaml"), dict(shaping=True, inv_switch_prob=0.0))
    traces = {}
    for arm in ("care_learned", "plain_ppo"):
        ck = glob.glob(f"{runs_dir}/{arm}/*_seed{seed}.pt")[0]
        snap = torch.load(ck, weights_only=False)["child"]
        w = BatchedWorld(WorldConfig(**wc.__dict__), B, seed=777)
        c = ChildEmergent(acfg_for(raw, arm), w, seed=5, rollout_len=128); c.load(snap); c.attach(w.reset(777))
        bufs = []
        with torch.no_grad():
            for r in range(pre + post):
                if r == pre:
                    w.cfg.mu_variant = "poison"
                bufs.append(c.rollout(w))
        traces[arm] = dict(planes=torch.cat([b["planes"] for b in bufs]).numpy(), D=torch.cat([b["Dtil"] for b in bufs]).numpy(),
                           hurt=torch.cat([b["contact"] for b in bufs]).numpy(), mask=torch.cat([b["mask"] for b in bufs]).numpy())
    S = traces["plain_ppo"]["D"].shape[0]; t_flip = pre * 128
    env = int(np.argmax(traces["care_learned"]["mask"][t_flip:].sum(0) + traces["plain_ppo"]["mask"][t_flip:].sum(0)))
    lvl = {a: -np.convolve(traces[a]["D"].mean(1), np.ones(32) / 32, mode="same") for a in traces}
    S = S - 16                                     # drop the smoothing edge at the end
    frames = list(range(96, S, 3))
    fig = plt.figure(figsize=(10, 5.2), facecolor=SURF)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1])
    axg = {a: fig.add_subplot(gs[0, i]) for i, a in enumerate(("care_learned", "plain_ppo"))}
    axl = fig.add_subplot(gs[1, :])
    ims, evt = {}, {}
    for a, ax in axg.items():
        ims[a] = ax.imshow(grid(traces[a]["planes"][frames[0], env]), cmap=CMAP, vmin=0, vmax=5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("raised by a responsive caregiver" if a == "care_learned" else "plain PPO", fontsize=10,
                     color=BLUE if a == "care_learned" else PINK)
        evt[a] = ax.text(0.5, -0.05, "", transform=ax.transAxes, ha="center", va="top", fontsize=11, fontweight="bold", color="#e34948")
    for a, col in (("care_learned", BLUE), ("plain_ppo", PINK)):
        axl.plot(np.arange(S), lvl[a][:S], color=col, lw=2, label="raised by a responsive caregiver" if a == "care_learned" else "plain PPO")
    axl.axvline(t_flip, color=INK2, ls="--", lw=1); axl.text(t_flip + 5, axl.get_ylim()[1], "food turns poisonous", va="top", fontsize=8, color=INK2)
    cur = axl.axvline(frames[0], color="#0b0b0b", lw=0.8)
    axl.set_xlim(96, S); axl.set_xlabel("step (all learning switched off)"); axl.set_ylabel("level (64 worlds)")
    axl.legend(fontsize=8, loc="lower left", frameon=False)
    for sp in ("top", "right"):
        axl.spines[sp].set_visible(False)
    fig.suptitle("green food · red hazard · blue agent — weights frozen; after the dashed line food injures", fontsize=9, color=INK2)
    banner = axl.text(0.99, 0.95, "", transform=axl.transAxes, ha="right", va="top", fontsize=11, fontweight="bold")

    def step(i):
        t = frames[i]
        for a in axg:
            ims[a].set_data(grid(traces[a]["planes"][t, env]))
            evt[a].set_text("HURT" if traces[a]["hurt"][max(0, t - 2):t + 1, env].any() else "")
        cur.set_xdata([t, t])
        banner.set_text("FOOD IS NOW POISON" if t >= t_flip else ""); banner.set_color("#e34948")
        return []
    anim = animation.FuncAnimation(fig, step, frames=len(frames), interval=120)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    anim.save(os.path.join(out, "poison_side_by_side.gif"), writer=animation.PillowWriter(fps=8), dpi=75)
    plt.close(fig)


def infancy_gif(out, B=64, updates=30, T=128):
    raw = yaml.safe_load(open(os.path.join(STEP1, "configs", "step1.yaml")))
    raw["child"]["ppo"]["chunk"] = 16; raw["child"]["ppo"]["burn_in"] = 8
    wc = WorldConfig.from_yaml(os.path.join(STEP1, "configs", "step1.yaml"), dict(shaping=True, inv_switch_prob=1 / 1500))
    w = BatchedWorld(wc, B, seed=11)
    c = ChildEmergent(acfg_for(raw, "care_learned"), w, seed=11, rollout_len=T); c.attach(w.reset(11))
    carer = Carer(mode="learned", lam=(0.005, 0.3), seed=11); c.carer = carer
    for u in range(updates):                     # the first fifth of a life: infancy
        carer.age = u / 150
        c.update(w, 0.2, 1.4, 0.956); carer.update()
    b = c.buf
    cry, tend, e = b["cact"].numpy(), b["tend"].numpy(), b["body"][..., 0].numpy()
    m = b["mask"].numpy().astype(bool)
    hi, lo = m & (e < 0.5), m & (e > 0.85)
    honest = float(cry[hi].mean() - cry[lo].mean()) if hi.any() and lo.any() else float("nan")
    with torch.no_grad():
        rb = c.rollout(w)
    pl, cry, tend, e = rb["planes"].numpy(), rb["cact"].numpy(), rb["tend"].numpy(), rb["body"][..., 0].numpy()
    env = int(np.argsort(cry.mean(0))[len(cry[0]) // 2])        # the MEDIAN crier, not a hand-picked one
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(8.6, 4.4), gridspec_kw={"width_ratios": [1.1, 1]}, facecolor=SURF)
    im = ax.imshow(grid(pl[0, env]), cmap=CMAP, vmin=0, vmax=5); ax.set_xticks([]); ax.set_yticks([])
    lab = ax.text(0.5, -0.05, "", transform=ax.transAxes, ha="center", va="top", fontsize=12, fontweight="bold")
    axb.set_xlim(0, T); axb.set_ylim(-0.15, 1.05)
    le, = axb.plot([], [], color="#1baf7a", lw=2, label="energy")
    sc = axb.scatter([], [], marker="v", color="#eb6834", s=30, label="cry")
    st = axb.scatter([], [], marker="^", color=BLUE, s=30, label="tended")
    axb.legend(fontsize=8, loc="lower right", frameon=False); axb.set_xlabel("step")
    for sp in ("top", "right"):
        axb.spines[sp].set_visible(False)
    fig.suptitle(f"An infant (first fifth of its life) and its caregiver, who hears the cry but never sees the body.\n"
                 f"All 64 infants: P(cry | hungry) − P(cry | full) = {honest:+.3f}; shown: the median crier", fontsize=9, color=INK2)

    def step(t):
        im.set_data(grid(pl[t, env]))
        lab.set_text("cries → tended" if cry[t, env] and tend[t, env] else ("cries" if cry[t, env] else ""))
        lab.set_color(BLUE if tend[t, env] else "#eb6834")
        ts = np.arange(t + 1)
        le.set_data(ts, e[:t + 1, env])
        sc.set_offsets(np.c_[ts[cry[:t + 1, env] > 0], np.full((cry[:t + 1, env] > 0).sum(), -0.06)])
        st.set_offsets(np.c_[ts[tend[:t + 1, env] > 0], np.full((tend[:t + 1, env] > 0).sum(), -0.11)])
        return []
    anim = animation.FuncAnimation(fig, step, frames=T, interval=110)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    anim.save(os.path.join(out, "infancy_crying.gif"), writer=animation.PillowWriter(fps=9), dpi=75)
    plt.close(fig)
    return honest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(STEP1, "results", "e42_remote", "e42", "runs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "figures", "e42"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(4)
    poison_gif(a.runs, a.out); print("poison gif done")
    print("infancy honest-cry stat:", infancy_gif(a.out)); print(sorted(os.listdir(a.out)))
