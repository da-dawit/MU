"""The body (ADR-E54; OBS 5.152): how one's own fingertips answer a command, learned from play (cw_objworld.HandWorld).

  PYTHONPATH=. /venv/main/bin/python scripts/train_hand5.py --data results/cw_objects5,results/cw_objects5/play2 \\
      --out results/cw_objects5/hand7.pt [--steps 20000]

Every task's play (collect_objects5 records tips, command and next tips) trains one hand model, batches alternating
between tasks. Reported per task on held-out play: how much of the fingertips' departure from their commands (the
next tips minus the commanded targets) the model explains, i.e. how much better it knows its hand than "the tips go
where commanded" (lag, stops at faces, sticking, being carried).
"""
from __future__ import annotations

import argparse, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import cw_objworld as OW                                    # noqa: E402

TASKS = "pushing,picking,stacking2,pick_and_place,towers,general,creative_stacked_blocks"


def load(path, dev):
    z = np.load(path)
    t = {k: torch.as_tensor(z[k], device=dev) for k in ("mov", "fix", "tips", "cmd", "tips2")}
    t["dt"] = t["tips2"] - t["tips"]
    return t


def split(t, frac=0.1):
    n = len(t["mov"]); cut = int(n * (1 - frac))
    return {k: v[:cut] for k, v in t.items()}, {k: v[cut:] for k, v in t.items()}


@torch.no_grad()
def explained(hm, t, batch=4096):
    """1 - SSE(model) / SSE(kinematic: the tips go where commanded), over the fingertips' changes."""
    err, base = 0.0, 0.0
    for i in range(0, len(t["mov"]), batch):
        s = slice(i, i + batch)
        p = hm(t["mov"][s], t["fix"][s], t["tips"][s], t["cmd"][s]).mean(0)
        y = t["dt"][s]; kin = t["cmd"][s].view(-1, 3, 3)
        err += float(((p - y) ** 2).sum()); base += float(((kin - y) ** 2).sum())
    return 1 - err / max(base, 1e-12)


def train(data, steps, dev, batch=512, lr=1e-3, K=3, h=128, m=64, seed=0, log=print):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    hm = OW.HandWorld(K=K, h=h, m=m).to(dev)
    names = list(data)
    samp = {k: torch.as_tensor(rng.integers(0, len(data[k]["mov"]), min(4000, len(data[k]["mov"]))), device=dev) for k in names}
    hm.fit_norm(*[[data[k][f][samp[k]] for k in names] for f in ("mov", "fix", "tips", "cmd")],
                dt=[data[k]["dt"][samp[k]] for k in names])
    w = np.array([len(data[k]["mov"]) for k in names], float); w /= w.sum()
    opt = torch.optim.Adam(hm.parameters(), lr=lr); t0 = time.time()
    for step in range(steps):
        d = data[names[rng.choice(len(names), p=w)]]
        i = torch.as_tensor(rng.integers(0, len(d["mov"]), batch), device=dev)
        loss = hm.loss(d["mov"][i], d["fix"][i], d["tips"][i], d["cmd"][i], d["dt"][i])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if (step + 1) % max(1, steps // 10) == 0:
            log(f"  step {step + 1}/{steps}: loss {float(loss):.4f} ({time.time() - t0:.0f}s)")
    return hm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/cw_objects5,results/cw_objects5/play2")
    ap.add_argument("--tasks", default=TASKS)
    ap.add_argument("--out", default="results/cw_objects5/hand7.pt")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0, help="a model seed: its own initial weights and batches")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    tr, va = {}, {}
    for task in a.tasks.split(","):
        parts = [split(load(os.path.join(d_, f"{task}.npz"), dev))
                 for d_ in a.data.split(",") if os.path.exists(os.path.join(d_, f"{task}.npz"))]
        tr[task] = {k: torch.cat([p_[0][k] for p_ in parts]) for k in parts[0][0]}
        va[task] = {k: torch.cat([p_[1][k] for p_ in parts]) for k in parts[0][1]}
        log(f"{task}: {len(tr[task]['mov'])} training transitions from {len(parts)} plays")
    hm = train(tr, a.steps, dev, seed=a.seed, log=log)
    for task in va:
        log(f"{task}: the hand model explains {explained(hm, va[task]):.0%} of how the fingertips depart from their "
            f"commands on held-out play")
    torch.save({"state": hm.state_dict(), "K": hm.K, "h": 128, "m": 64, "tasks": list(va), "seed": a.seed}, a.out)
    log(f"saved {a.out}")


if __name__ == "__main__":
    main()
