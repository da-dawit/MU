"""Consolidate new experience into a learned model, together with all of its earlier experience (OBS 5.113).

  PYTHONPATH=. /venv/main/bin/python scripts/cw_consolidate.py --model results/cw_life/model.pt \\
      --exp results/cw_life/experience.npz results/cw_grip_play/play.npz --out results/cw_life_grip [--epochs 12]

As the life's own learning rounds: the model goes on learning (normalizers kept) on everything at once, with emotional
salience and imagination's own unrolled error; the per-episode felt contexts are learned afresh (the life's are not
kept). Saves model.pt (with its sizes) to --out.
"""
from __future__ import annotations

import argparse, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import cw_mu2 as M                                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/cw_life/model.pt")
    ap.add_argument("--exp", nargs="+", default=["results/cw_life/experience.npz"])
    ap.add_argument("--out", default="results/cw_life_grip")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--salience", type=float, default=0.5)
    ap.add_argument("--unroll", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--lr", type=float, default=3e-4, help="continued learning: smaller than a fresh model's 1e-3")
    ap.add_argument("--max_r", type=float, default=0.22, help="drop episodes whose cube leaves the arena (m from centre)")
    ap.add_argument("--max_z", type=float, default=0.30, help="... or rises above this (m)")
    ap.add_argument("--sample", type=int, default=0, help="> 0: only this many episodes of the FIRST experience file, "
                    "drawn at random (a short consolidation: the new experience with a sample of the old)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.backends.cuda.matmul.allow_tf32 = True
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    m = M.load_model(a.model, dev); ck = torch.load(a.model, map_location="cpu")
    D, off = {"S": [], "A": [], "S2": [], "EP": []}, 0
    for f in a.exp:                             # a cube thrown out of the arena makes imagination's unrolled error
        d = np.load(f)                          # enormous and wrecks learning (OBS 5.113): drop those episodes
        c = d["S2"][:, M.D_CPOS]
        out = (np.linalg.norm(c[:, :2], axis=1) > a.max_r) | (c[:, 2] > a.max_z)
        bad = np.unique(d["EP"][out]); keep = ~np.isin(d["EP"], bad)
        if a.sample and f == a.exp[0]:
            eps = np.setdiff1d(np.unique(d["EP"]), bad)
            keep &= np.isin(d["EP"], np.random.default_rng(a.seed).choice(eps, min(a.sample, len(eps)), replace=False))
        for k in ("S", "A", "S2"):
            D[k].append(d[k][keep].astype(np.float32))
        D["EP"].append(d["EP"][keep] + off); off += int(d["EP"].max()) + 1
        log(f"{f}: {int(keep.sum())} of {len(d['S'])} transitions kept ({len(bad)} episodes dropped: cube left the arena)")
    D = {k: np.concatenate(v) for k, v in D.items()}
    Z = torch.nn.Parameter(torch.zeros(off, m.dz, device=dev))
    t0 = time.time()
    M.train(m, Z, D, dev, epochs=a.epochs, lr=a.lr, log=log, seed=a.seed, salience=a.salience, unroll=a.unroll)
    log(f"consolidated {len(D['S'])} transitions in {time.time() - t0:.0f}s")
    torch.save({"model": m.state_dict(), "dz": m.dz, "split": m.split, "world_h": ck.get("world_h", 512),
                "world_layers": ck.get("world_layers", 4)}, os.path.join(a.out, "model.pt"))
    log("saved", os.path.join(a.out, "model.pt"))


if __name__ == "__main__":
    main()
