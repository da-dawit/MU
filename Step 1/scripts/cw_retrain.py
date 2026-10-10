"""Does a better world model, learned from the same experience, make MU act better? (OBS 5.107)

  PYTHONPATH=. /venv/main/bin/python scripts/cw_retrain.py --exp results/cw_v23/experience.npz --out results/cw_v23_big
      [--h 768 --layers 5 --epochs 60 --unroll 4]

Trains a fresh body-and-world model (the world part as wide and deep as asked) on a saved life's experience, with more
epochs and imagination's own multi-step error, and saves it as model.pt (then test it with cw_tune.py or cw_run2.py
--eval_only). Logs the validation fit with and without the felt context.
"""
from __future__ import annotations

import argparse, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import cw_mu2 as M                                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="results/cw_v23/experience.npz")
    ap.add_argument("--out", default="results/cw_v23_big")
    ap.add_argument("--h", type=int, default=768)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--unroll", type=int, default=4)
    ap.add_argument("--salience", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    D = dict(np.load(a.exp)); n_ep = int(D["EP"].max()) + 1
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    log(f"experience: {len(D['S'])} transitions, {n_ep} episodes")
    m = M.BodyWorld(dz=M.DZ, split=True, world_h=a.h, world_layers=a.layers).to(dev)
    Z = torch.nn.Parameter(torch.zeros(n_ep, m.dz, device=dev))
    t0 = time.time()
    M.train(m, Z, D, dev, epochs=a.epochs // 2, fresh=True, log=log, seed=a.seed)
    M.train(m, Z, D, dev, epochs=a.epochs - a.epochs // 2, log=log, seed=a.seed + 1, salience=a.salience, unroll=a.unroll)
    log(f"trained in {time.time() - t0:.0f}s")
    torch.save({"model": m.state_dict(), "dz": m.dz, "split": True, "world_h": a.h, "world_layers": a.layers},
               os.path.join(a.out, "model.pt"))
    log("saved", os.path.join(a.out, "model.pt"))


if __name__ == "__main__":
    main()
