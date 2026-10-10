"""What does MU's model believe about its own grips? (OBS 5.113) Fixed grip-and-lift commands, imagined vs real.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_pick_probe.py --model results/cw_life/model.pt
      [--out results/cw_life/pick_probe.json]

250 picking worlds (P10d, seeds 980,000+). CausalWorld's grasp program (MU's innate reflex) grasps and starts to lift;
three steps into the rise, each robot is handed one fixed command in MU's own grip synergy, held for T steps:
grip set-point d (m past the faces; >= 4 mm is a full squeeze) and rise per step, nothing else. 5 x 5 cells, 10 robots
each. Per cell: the cube's real rise after T steps, and the rise the model imagines, from the handover state, for the
same command (all members, the robot's felt context reset to 0 as at the start of a plan... here MU's own felt context
is not running, so z = 0).
If the model knows firm grips lift and weak ones slip, the planner is at fault; if it believes a weak grip lifts as
well as a firm one, the model is.
"""
from __future__ import annotations

import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu as M1                                         # noqa: E402
from step1.external import cw_mu2 as M                                         # noqa: E402
import cw_pilot as P                                                           # noqa: E402
from cw_run2 import HandBabble                                                 # noqa: E402

GRIPS = [0.0, 0.002, 0.004, 0.008, 0.012]
LIFTS = [0.0, 0.003, 0.006, 0.012, 0.024]
SMAX = 0.04                                                                    # so the fastest rise is expressible


@torch.no_grad()
def imagine(m, s0, p, T, lo, hi, dev):
    """Roll all members T steps under the fixed synergy command p (n, 14): cube heights (T, n), ensemble mean."""
    s = s0[None].expand(m.k, -1, -1).contiguous(); z = torch.zeros(1, len(s0), m.dz, device=dev); out = []
    for _ in range(T):
        mv = M.synergy_moves(s, p[None].expand(m.k, -1, -1), True, SMAX)
        s = m.step(s, (s[..., M.D_TIP] + mv).clamp(lo, hi), z)
        out.append(s[..., M.D_CPOS][..., 2].mean(0))
    return torch.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/cw_life/model.pt")
    ap.add_argument("--per", type=int, default=10)
    ap.add_argument("--T", type=int, default=30)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = M.load_model(a.model, dev)
    cells = [(d, l) for d in GRIPS for l in LIFTS]; n = len(cells) * a.per
    cell_of = np.repeat(np.arange(len(cells)), a.per)
    p = torch.zeros(n, 14, device=dev)
    for i, c in enumerate(cell_of):
        p[i, 4], p[i, 2] = cells[c][0], cells[c][1]
    lo, hi = torch.as_tensor(M1.LOW, device=dev), torch.as_tensor(M1.HIGH, device=dev)
    rng = np.random.default_rng(11)
    pool = CWPool(n, {"task_generator_id": "picking"}, P.WORLD)
    O = pool.protocol("picking", ["P10d"] * n, list(range(980_000, 980_000 + n)))
    hb = HandBabble(n, rng, reflex=0.1, careful=3); hb.pool = pool
    since = np.full(n, -1); start = np.full(n, -1); h0 = np.full(n, np.nan); hT = np.full(n, np.nan)
    imag = np.full(n, np.nan); hmax = np.full(n, np.nan)
    for t in range(250):
        act = hb(O)
        lifting = getattr(hb, "lib_phase", np.full(n, -1)) == 2
        since = np.where(lifting & (since < 0), t, since)
        go = (since >= 0) & (t - since == 3)                                   # the handover: now
        if go.any():
            idx = np.nonzero(go)[0]
            s0 = M._T(M1.dyn_state(O), dev)[idx]
            imag[idx] = imagine(m, s0, p[idx], a.T, lo, hi, dev)[-1].cpu().numpy()
            start[idx] = t; h0[idx] = O[idx, M1.CPOS][:, 2]
        mine = (start >= 0) & (t - start < a.T)
        if mine.any():
            idx = np.nonzero(mine)[0]
            s = M._T(M1.dyn_state(O), dev)[idx]
            mv = M.synergy_moves(s, p[idx], True, SMAX).cpu().numpy()
            act[idx] = np.clip(O[idx][:, M1.TIP] + mv, M1.LOW, M1.HIGH)
        O, _, _, _ = pool.step(act)
        hmax = np.where(mine, np.fmax(hmax, O[:, M1.CPOS][:, 2]), hmax)
        done = (start >= 0) & (t - start == a.T - 1)
        hT[done] = O[done, M1.CPOS][:, 2]
        if ((start >= 0) & (t - start < a.T)).sum() == 0 and (since >= 0).all() and t > 60:
            break
    pool.close()
    ok = ~np.isnan(hT)
    print(f"handed over and followed: {int(ok.sum())} of {n}")
    print("rise of the cube's centre after T steps, cm: real (imagined); max real rise in brackets")
    print("grip \\ lift " + " ".join(f"{l * 1000:>16.0f}mm" for l in LIFTS))
    out = {}
    for d in GRIPS:
        row = []
        for l in LIFTS:
            c = cells.index((d, l)); sel = ok & (cell_of == c)
            real, im, mx = (np.nanmean(x[sel] - h0[sel]) * 100 for x in (hT, imag, hmax))
            out[f"d{d * 1000:.0f}_l{l * 1000:.0f}"] = dict(n=int(sel.sum()), real=float(real), imagined=float(im), max=float(mx))
            row.append(f"{real:5.1f} ({im:5.1f}) [{mx:4.1f}]")
        print(f"{d * 1000:4.0f}mm      " + " ".join(f"{r:>18s}" for r in row), flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
