"""Imagination variants on development worlds (never the test seeds): where is the limit, planner or model? (OBS 5.91)

  PYTHONPATH=. /venv/main/bin/python scripts/cw_tune.py --model results/cw_mu2/model.pt --variants '[{}, {"H": 20}]'

Each variant: Mind keyword arguments (H, N, iters, elite, caution, jump_after) and imagination weights (w_tip, w_goal,
w_rot, w_move). Worlds: 64 space-A worlds (32 P10 + 32 P10d, seeds 900,000+), the same for every variant.
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu2 as M                                         # noqa: E402
import cw_pilot as P                                                           # noqa: E402
from cw_run2 import episode, metrics                                           # noqa: E402

WEIGHTS = ("w_tip", "w_goal", "w_rot", "w_move")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/cw_mu2/model.pt")
    ap.add_argument("--task", default="pushing")
    ap.add_argument("--variants", default='[{}]')
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", default="")
    ap.add_argument("--protocol", default="", help="every world from this protocol (e.g. P11); default: P10/P10d mixed")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.model, map_location=dev)
    m = M.BodyWorld(dz=ck.get("dz", M.DZ), split=bool(ck.get("split", False))).to(dev); m.load_state_dict(ck["model"])
    pool = CWPool(a.n, {"task_generator_id": a.task}, P.WORLD)
    names = [a.protocol] * a.n if a.protocol else ["P10" if i % 2 else "P10d" for i in range(a.n)]
    seeds = [900_000 + i for i in range(a.n)]
    out = []
    for v in json.loads(a.variants):
        kw = {k: x for k, x in v.items() if k not in WEIGHTS}; t0 = time.time()
        mind = M.Mind(m, dev, a.n, compile="default", **kw)
        for k in WEIGHTS:
            if k in v:
                mind.imag.w[k[2:]] = v[k]
        F, _ = episode(pool, names, seeds, lambda O: mind.act(O), mind.observe, bench=a.task)
        r = metrics(F)
        row = dict(variant=v, last=float(r["last"].mean()), solved=float((r["last"] > 0.9).mean()), full=float(r["full"].mean()),
                   jumps=mind.log["jumps"], seconds=round(time.time() - t0))
        out.append(row); print(json.dumps(row), flush=True)
    pool.close()
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
