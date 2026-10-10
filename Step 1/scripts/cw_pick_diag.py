"""Why does MU not pick? (OBS 5.95)

  PYTHONPATH=. /venv/main/bin/python scripts/cw_pick_diag.py --model results/cw_pick/model.pt [--n 64] [--mind '{...}']

1. PREDICTING A LIFT: hand babbling with the grasp reflex on fresh picking worlds (P10d, seeds 980,000+). On the
   transitions where the cube rises, how much rise does the world model predict (slope of predicted on actual), and
   how far off is the cube 4 and 12 steps into a lift, rolled out open loop from the executed commands?
2. KEEPING A LIFT: the reflex grasps and starts to lift; three steps into the rise, MU takes over with the episode's own
   goal in the air. Does its imagination keep the cube up and bring it to the goal (fractional success, height)?
   If yes, MU's difficulty is getting into a grasp, not holding or lifting.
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
def predicted_rise(m, S, A, S2, z, dev):
    """One-step predicted vs actual cube height change for transitions (n, ...), ensemble mean."""
    s, a = (torch.as_tensor(x, dtype=torch.float32, device=dev)[None].expand(m.k, -1, -1) for x in (S, A))
    nxt = m.step(s, a, torch.as_tensor(z, dtype=torch.float32, device=dev)[None] if m.dz else None)
    return (nxt[..., M.D_CPOS][..., 2].mean(0).cpu().numpy() - S[:, M.D_CPOS][:, 2]), S2[:, M.D_CPOS][:, 2] - S[:, M.D_CPOS][:, 2]


@torch.no_grad()
def open_loop(m, Sq, Aq, z, dev, k):
    """Roll the model k steps from Sq[:, 0] with the executed commands Aq (n, k, 9): predicted cube heights (n, k)."""
    s = torch.as_tensor(Sq[:, 0], dtype=torch.float32, device=dev)[None].expand(m.k, -1, -1)
    zz = torch.as_tensor(z, dtype=torch.float32, device=dev)[None] if m.dz else None; out = []
    for j in range(k):
        s = m.step(s, torch.as_tensor(Aq[:, j], dtype=torch.float32, device=dev)[None].expand(m.k, -1, -1), zz)
        out.append(s[..., M.D_CPOS][..., 2].mean(0).cpu().numpy())
    return np.stack(out, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/cw_pick/model.pt")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--mind", default='{"synergy": true, "H": 20}')
    ap.add_argument("--out", default="")
    ap.add_argument("--careful", type=int, default=3, help="the reflex: 0 first, 3 CausalWorld's own grasp program")
    ap.add_argument("--reflex", type=float, default=0.1)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = M.load_model(a.model, dev)
    rng = np.random.default_rng(11); n = a.n; res = {}
    pool = CWPool(n, {"task_generator_id": "picking"}, P.WORLD)
    names, seeds = ["P10d"] * n, list(range(980_000, 980_000 + n))

    # 1. predicting a lift
    O = pool.protocol("picking", names, seeds); hb = HandBabble(n, rng, reflex=a.reflex, careful=a.careful); hb.pool = pool
    lifting = lambda: (getattr(hb, "lib_phase", np.full(n, -1)) == 2).astype(int) * 2 if a.careful == 3 else hb.phase.copy()
    S, A, S2, PH = [], [], [], []
    for t in range(EP):
        act = hb(O); O2, _, _, _ = pool.step(act)
        S.append(M1.dyn_state(O)); A.append(act); S2.append(M1.dyn_state(O2)); PH.append(lifting()); O = O2
    S, A, S2, PH = (np.stack(x, 1) for x in (S, A, S2, PH))                     # (n, T, ...)
    z0 = np.zeros((n, M.DZ if m.dz else 1), np.float32)
    flatS, flatA, flatS2 = S.reshape(-1, S.shape[-1]), A.reshape(-1, 9), S2.reshape(-1, S2.shape[-1])
    pred, true = predicted_rise(m, flatS, flatA, flatS2, np.repeat(z0, EP, 0), dev)
    lift = true > 0.003
    slope = float((pred[lift] * true[lift]).sum() / max((true[lift] ** 2).sum(), 1e-12)) if lift.any() else float("nan")
    res["lift transitions"] = int(lift.sum())
    res["predicted / actual rise per step (slope)"] = slope
    res["mean actual rise mm (lifts)"] = float(true[lift].mean() * 1000) if lift.any() else 0.0
    res["mean predicted rise mm (lifts)"] = float(pred[lift].mean() * 1000) if lift.any() else 0.0
    starts = [(i, t) for i in range(n) for t in range(1, EP - 12) if PH[i, t] == 2 and PH[i, t - 1] != 2]
    if starts:
        Sq = np.stack([S[i, t:t + 12] for i, t in starts]); Aq = np.stack([A[i, t:t + 12] for i, t in starts])
        zq = open_loop(m, Sq, Aq, np.zeros((len(starts), z0.shape[1]), np.float32), dev, 12)
        tz = np.stack([S2[i, t:t + 12, M.D_CPOS][:, 2] for i, t in starts])
        res["lift starts"] = len(starts)
        for k in (4, 12):
            res[f"actual rise after {k} steps cm"] = float((tz[:, k - 1] - Sq[:, 0, M.D_CPOS][:, 2]).mean() * 100)
            res[f"predicted rise after {k} steps cm"] = float((zq[:, k - 1] - Sq[:, 0, M.D_CPOS][:, 2]).mean() * 100)
    print(json.dumps(res, indent=1), flush=True)

    # 2. keeping a lift: the reflex lifts, MU takes over three steps into the rise
    O = pool.protocol("picking", names, seeds); hb = HandBabble(n, rng, reflex=a.reflex, careful=a.careful); hb.pool = pool
    kw = json.loads(a.mind); wts = {k: kw.pop(k) for k in list(kw) if k.startswith("w_")}   # imagination weights
    mind = M.Mind(m, dev, n, **kw); mine = np.zeros(n, bool); since = np.full(n, -1)
    for k, v in wts.items():
        mind.imag.w[k[2:]] = v
    zmax = np.zeros(n); I = None
    for t in range(EP):
        act_hb = hb(O); act_mu = mind.act(O)
        since = np.where((lifting() == 2) & (since < 0), t, since)
        mine |= (since >= 0) & (t - since >= 3)
        act = np.where(mine[:, None], act_mu, act_hb); O2, _, _, I = pool.step(act)
        mind.observe(O, act, O2); O = O2
        zmax = np.where(mine, np.maximum(zmax, O[:, M1.CPOS][:, 2] - O[:, M1.CSIZE][:, 0] / 2), zmax)
    fs = np.array([i["fractional_success"] for i in I])
    goal_h = O[:, M1.GPOS][:, 2] - O[:, M1.CSIZE][:, 0] / 2
    res2 = {"handed over": int(mine.sum()), "fs (handed over)": float(fs[mine].mean()) if mine.any() else 0.0,
            "max height reached cm (handed over)": float(zmax[mine].mean() * 100) if mine.any() else 0.0,
            "goal height cm (handed over)": float(goal_h[mine].mean() * 100) if mine.any() else 0.0,
            "final height cm (handed over)": float((O[mine, M1.CPOS][:, 2] - O[mine, M1.CSIZE][:, 0] / 2).mean() * 100) if mine.any() else 0.0}
    print(json.dumps(res2, indent=1), flush=True); res.update(res2)
    pool.close()
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
