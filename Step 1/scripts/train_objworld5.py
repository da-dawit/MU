"""One object-centric world model from play in several tasks (ADR-E54, items 1-2).

  PYTHONPATH=. /venv/main/bin/python scripts/train_objworld5.py --data results/cw_objects5 \\
      --tasks pushing,picking,stacking2,pick_and_place --out results/cw_objects5/objworld.pt [--steps 20000] [--seed 0]

Every task's record (collect_objects5; --data takes several folders, each a play) trains the same model: batches alternate between tasks (their object counts
differ), in proportion to their size. Reported per task on held-out play (its last tenth): how much of the objects'
motion the model explains (1 - its squared error over that of predicting no motion), for all steps and for the steps
an object rose (a lift, which the grip has to learn).
"""
from __future__ import annotations

import argparse, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import cw_objworld as OW                                    # noqa: E402


def load(path, dev):
    z = np.load(path)
    t = {k: torch.as_tensor(z[k], device=dev) for k in ("mov", "fix", "tips", "cmd", "mov2")}
    t["d"] = OW.delta_objects(t["mov"], t["mov2"])
    return t


def split(t, frac=0.1):
    n = len(t["mov"]); cut = int(n * (1 - frac))
    return {k: v[:cut] for k, v in t.items()}, {k: v[cut:] for k, v in t.items()}


@torch.no_grad()
def explained(wm, t, batch=4096):
    """1 - SSE / SSE(no motion) of the objects' position change, over all steps and over the steps an object rose."""
    if not t["mov"].shape[1] or not len(t["mov"]):
        return float("nan"), float("nan")
    err, base, err_l, base_l = 0.0, 0.0, 0.0, 0.0
    for i in range(0, len(t["mov"]), batch):
        s = slice(i, i + batch)
        p = wm(t["mov"][s], t["fix"][s], t["tips"][s], t["cmd"][s]).mean(0)[..., 0:3]
        y = t["d"][s][..., 0:3]
        e, b = ((p - y) ** 2).sum(-1), (y ** 2).sum(-1)
        lift = y[..., 2] > 0.001
        err += float(e.sum()); base += float(b.sum()); err_l += float(e[lift].sum()); base_l += float(b[lift].sum())
    return 1 - err / max(base, 1e-12), (1 - err_l / base_l) if base_l > 0 else float("nan")


def train(data, steps, dev, batch=512, lr=1e-3, K=5, h=128, m=64, seed=0, log=print):
    """data: {task: tensors}. Returns the model."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    wm = OW.ObjectWorld(K=K, h=h, m=m).to(dev)
    names = [k for k, v in data.items() if v["mov"].shape[1]]
    samp = {k: torch.as_tensor(rng.integers(0, len(data[k]["mov"]), min(4000, len(data[k]["mov"]))), device=dev) for k in names}
    wm.fit_norm(*[[data[k][f][samp[k]] for k in names] for f in ("mov", "fix", "tips", "cmd")],
                d=[data[k]["d"][samp[k]] for k in names])
    w = np.array([len(data[k]["mov"]) for k in names], float); w /= w.sum()
    opt = torch.optim.Adam(wm.parameters(), lr=lr); t0 = time.time()
    for step in range(steps):
        k = names[rng.choice(len(names), p=w)]; d = data[k]
        i = torch.as_tensor(rng.integers(0, len(d["mov"]), batch), device=dev)
        loss = wm.loss(d["mov"][i], d["fix"][i], d["tips"][i], d["cmd"][i], d["d"][i])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if (step + 1) % max(1, steps // 10) == 0:
            log(f"  step {step + 1}/{steps}: loss {float(loss):.4f} ({time.time() - t0:.0f}s)")
    return wm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/cw_objects5")
    ap.add_argument("--tasks", default="pushing,picking,stacking2,pick_and_place")
    ap.add_argument("--out", default="results/cw_objects5/objworld.pt")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="a model seed: its own initial weights and batches (each life its own)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    tr, va, each = {}, {}, {}
    for task in a.tasks.split(","):                       # --data a,b: every play of the task (OBS 5.152: two plays,
        folders = [d_ for d_ in a.data.split(",") if os.path.exists(os.path.join(d_, f"{task}.npz"))]   # one approaching
        parts = [split(load(os.path.join(d_, f"{task}.npz"), dev)) for d_ in folders]   # from one side, one beside the
        tr[task] = {k: torch.cat([p_[0][k] for p_ in parts]) for k in parts[0][0]}      # object; OBS 5.281: play and
        va[task] = {k: torch.cat([p_[1][k] for p_ in parts]) for k in parts[0][1]}      # grasping play)
        each[task] = [(d_, p_[1]) for d_, p_ in zip(folders, parts)] if len(parts) > 1 else []
        log(f"{task}: {len(tr[task]['mov'])} training transitions from {len(parts)} plays, {tr[task]['mov'].shape[1]} "
            f"movable, {tr[task]['fix'].shape[1]} fixed objects")
    wm = train(tr, a.steps, dev, K=a.K, seed=a.seed, log=log)
    for task in va:
        e_all, e_lift = explained(wm, va[task])
        log(f"{task}: the model explains {e_all:.0%} of the objects' motion on held-out play, {e_lift:.0%} of lifts")
        for d_, v_ in each[task]:                          # with several plays, each play's own held-out tenth too
            e_all, e_lift = explained(wm, v_)
            log(f"  {task}, {d_}: {e_all:.0%} of the motion, {e_lift:.0%} of lifts")
    torch.save({"state": wm.state_dict(), "K": a.K, "h": 128, "m": 64, "tasks": list(va), "seed": a.seed}, a.out)
    log(f"saved {a.out}")


if __name__ == "__main__":
    main()
