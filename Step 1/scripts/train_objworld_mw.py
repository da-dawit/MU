"""MU's world model on the Sawyer, each member learning from its own share of the tasks (ADR-E65).
  PYTHONPATH=. python scripts/train_objworld_mw.py --data results/mw_learn/data --tasks a__1obj,b__1obj \
      --out results/mw_learn/objworld.pt [--steps 20000] [--share 0.75]

As train_objworld5.py (the same cw_objworld.ObjectWorld, the same report), with one change. Member k of the ensemble
learns only from a random share of the tasks (seed k). Members then agree where all their experience overlaps and
disagree on kinds of things only some of them have met. So their disagreement says "this is new to me", and MU tries
the thing for real instead of trusting its imagination (mw_mind.see). This is a task-level bootstrap (Efron 1979;
ensembles for uncertainty: Lakshminarayanan et al. 2017; disagreement as novelty: Pathak et al. 2019). On the first
box run (OBS 5.168) the members, all trained on everything, agreed on 33% of never-played things and were then right
81% of the time.
"""
from __future__ import annotations

import argparse, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_objworld as OW                                    # noqa: E402
from train_objworld5 import load, split, explained                               # noqa: E402


def train(data, steps, dev, batch=512, lr=1e-3, K=5, h=128, m=64, share=0.75, seed=0, log=print):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    wm = OW.ObjectWorld(K=K, h=h, m=m).to(dev)
    names = [k for k, v in data.items() if v["mov"].shape[1]]
    samp = {k: torch.as_tensor(rng.integers(0, len(data[k]["mov"]), min(4000, len(data[k]["mov"]))), device=dev) for k in names}
    wm.fit_norm(*[[data[k][f][samp[k]] for k in names] for f in ("mov", "fix", "tips", "cmd")],
                d=[data[k]["d"][samp[k]] for k in names])
    member = {k: torch.zeros(K, device=dev) for k in names}           # which members learn from each task
    for j in range(K):
        mine = np.random.default_rng(1000 + j + 100 * seed).permutation(len(names))[: max(1, int(round(share * len(names))))]
        for t in mine:
            member[names[t]][j] = 1.0
    for k in names:
        if member[k].sum() == 0:
            member[k][rng.integers(K)] = 1.0
    w = np.array([len(data[k]["mov"]) for k in names], float); w /= w.sum()
    opt = torch.optim.Adam(wm.parameters(), lr=lr); t0 = time.time()
    for step in range(steps):
        k = names[rng.choice(len(names), p=w)]; d = data[k]
        i = torch.as_tensor(rng.integers(0, len(d["mov"]), batch), device=dev)
        pred = wm(d["mov"][i], d["fix"][i], d["tips"][i], d["cmd"][i])                 # (K, B, N, 12)
        per = (((pred - d["d"][i][None]) / wm.scale) ** 2).mean(dim=(1, 2, 3))         # each member's loss
        loss = (per * member[k]).sum() / member[k].sum()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if (step + 1) % max(1, steps // 10) == 0:
            log(f"  step {step + 1}/{steps}: loss {float(loss):.4f} ({time.time() - t0:.0f}s)")
    return wm, {k: member[k].tolist() for k in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--share", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=0, help="a model seed: its own initial weights, batches and members' tasks")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    tr, va = {}, {}
    for task in a.tasks.split(","):
        t_, v_ = split(load(os.path.join(a.data, f"{task}.npz"), dev)); tr[task], va[task] = t_, v_
    wm, members = train(tr, a.steps, dev, K=a.K, share=a.share, seed=a.seed, log=log)
    for task in va:
        e_all, e_lift = explained(wm, va[task])
        log(f"{task}: the model explains {e_all:.0%} of the objects' motion on held-out play, {e_lift:.0%} of lifts; "
            f"members that learned from it {int(sum(members[task]))}/{a.K}")
    torch.save({"state": wm.state_dict(), "K": a.K, "h": 128, "m": 64, "tasks": list(va), "members": members}, a.out)
    log(f"saved {a.out}")


if __name__ == "__main__":
    main()
