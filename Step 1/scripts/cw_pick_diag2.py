"""Why does MU lose a lift it is handed? (OBS 5.113) Imagination vs reality in the 12 steps after the handover.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_pick_diag2.py --model results/cw_life/model.pt [--mind '{...}']
      [--out results/cw_life/pick_diag2.json]

As cw_pick_diag.py part 2: CausalWorld's grasp program (MU's innate reflex) grasps and lifts; three steps into the
rise, MU takes over. The program keeps running in the background, so at every step we also know what IT would command.
For each handed-over robot and each of the 12 steps after the handover:
  actual       the cube's real rise under MU's executed command
  pred_mu      the model's one-step predicted rise for MU's command (ensemble mean, MU's felt context)
  pred_reflex  the same for the program's command, in the same state (counterfactual)
  grip, lift   MU's chosen plan's first grip set-point (m; >= 0.004 is a full squeeze) and vertical move (m)
  imag_mu      the cube's height H steps on, imagined under MU's chosen plan
  imag_reflex  the same, imagined holding the program's command fixed relative to the fingertips
If imag_mu is high but reality falls, the model misjudges MU's own commands; if imag_mu is low while imag_reflex is
high, the planner never finds the lift the model knows; if both are low, the model does not believe in holding.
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

EP = 250


@torch.no_grad()
def one_step_rise(m, s, a, z):
    S = s[None].expand(m.k, -1, -1); A = a[None].expand(m.k, -1, -1)
    return (m.step(S, A, z[None])[..., M.D_CPOS][..., 2].mean(0) - s[:, M.D_CPOS][:, 2])


@torch.no_grad()
def imagine_height(m, s0, z, H, moves, lo, hi):
    """Roll all members H steps; moves(s, j) -> fingertip moves (K, n, 9). Returns the mean final cube height (n,)."""
    s = s0[None].expand(m.k, -1, -1).contiguous()
    for j in range(H):
        s = m.step(s, (s[..., M.D_TIP] + moves(s, j)).clamp(lo, hi), z[None])
    return s[..., M.D_CPOS][..., 2].mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/cw_life/model.pt")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--mind", default='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, '
                    '"caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}')
    ap.add_argument("--out", default="")
    ap.add_argument("--k_after", type=int, default=12, help="steps after the handover to follow")
    ap.add_argument("--every", type=int, default=1, help="print every n-th step")
    a = ap.parse_args(); K_AFTER = a.k_after
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = M.load_model(a.model, dev); n = a.n
    rng = np.random.default_rng(11)
    pool = CWPool(n, {"task_generator_id": "picking"}, P.WORLD)
    O = pool.protocol("picking", ["P10d"] * n, list(range(980_000, 980_000 + n)))
    hb = HandBabble(n, rng, reflex=0.1, careful=3); hb.pool = pool
    mind = M.Mind(m, dev, n, **json.loads(a.mind)); im = mind.imag
    lo, hi = im.lo, im.hi
    mine = np.zeros(n, bool); since = np.full(n, -1); rows = {k: [] for k in range(K_AFTER)}
    for t in range(EP):
        act_hb = hb(O); act_mu = mind.act(O)
        lifting = getattr(hb, "lib_phase", np.full(n, -1)) == 2
        since = np.where(lifting & (since < 0), t, since)
        mine |= (since >= 0) & (t - since >= 3)
        k_after = np.where(mine, t - since - 3, -1)
        sel = mine & (k_after < K_AFTER)
        act = np.where(mine[:, None], act_mu, act_hb)
        if sel.any():
            idx = np.nonzero(sel)[0]
            s = M._T(M1.dyn_state(O), dev)[idx]; z = mind.z()[idx]
            amu, ahb = M._T(act_mu, dev)[idx], M._T(act_hb, dev)[idx]
            pred_mu, pred_hb = one_step_rise(m, s, amu, z), one_step_rise(m, s, ahb, z)
            best = im.last_best[idx]                                             # (n_sel, H, D)
            imag_mu = imagine_height(m, s, z, im.H, lambda S, j: M.synergy_moves(S, best[None, :, j], im.grip, im.smax),
                                     lo, hi)
            off = (ahb - s[:, M.D_TIP])[None]                                    # the program's command, held
            imag_hb = imagine_height(m, s, z, im.H, lambda S, j: off.expand(m.k, -1, -1), lo, hi)
            h0 = s[:, M.D_CPOS][:, 2]
            q = s[:, M.D_CQ]; up = 1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2)          # cube's z axis . world z
            tilt = torch.rad2deg(torch.arccos(up.clamp(-1, 1)))
            rel = s[:, M.D_TIP].reshape(-1, 3, 3) - s[:, M.D_CPOS][:, None]
            gap = rel[..., :2].norm(dim=-1).mean(1) - s[:, M.D_SIZE][:, 0] / 2      # fingertips' mean distance off the axis - h
            tip_z = rel[..., 2].mean(1)                                             # fingertips' mean height vs the centre
            jumping = (mind.jump_t[idx] > 0).float()
        O2, _, _, _ = pool.step(act)
        if sel.any():
            real = M._T(M1.dyn_state(O2), dev)[idx][:, M.D_CPOS][:, 2] - h0
            for j, i in enumerate(idx):
                rows[int(k_after[i])].append(dict(actual=float(real[j]), pred_mu=float(pred_mu[j]),
                                                  pred_reflex=float(pred_hb[j]), grip=float(best[j, 0, 4]),
                                                  lift=float(best[j, 0, 2]), height=float(h0[j]),
                                                  imag_mu=float(imag_mu[j]), imag_reflex=float(imag_hb[j]),
                                                  tilt=float(tilt[j]), gap=float(gap[j]), tip_z=float(tip_z[j]),
                                                  jumping=float(jumping[j]), held=float(h0[j] > 0.04)))
        mind.observe(O, act, O2); O = O2
    pool.close()
    out = {}
    print("k  n   height  actual  pred_mu  pred_reflex   grip    lift  imag_mu  imag_reflex   tilt  gap  tip_z  jump  held"
          "   (cm; grip/lift/gap/tip_z in mm; tilt deg)")
    for k, r in rows.items():
        if not r or k % a.every:
            continue
        mean = {f: float(np.mean([x[f] for x in r])) for f in r[0]}; out[k] = dict(n=len(r), **mean)
        print(f"{k:2d} {len(r):3d}  {mean['height'] * 100:6.2f}  {mean['actual'] * 100:6.2f}  {mean['pred_mu'] * 100:7.2f}"
              f"  {mean['pred_reflex'] * 100:11.2f}  {mean['grip'] * 1000:5.1f}  {mean['lift'] * 1000:6.1f}"
              f"  {mean['imag_mu'] * 100:7.2f}  {mean['imag_reflex'] * 100:11.2f}  {mean['tilt']:5.1f}  {mean['gap'] * 1000:4.1f}"
              f"  {mean['tip_z'] * 1000:5.1f}  {mean['jumping']:4.2f}  {mean['held']:4.2f}", flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
