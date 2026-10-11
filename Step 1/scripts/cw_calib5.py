"""Per-task body constants for MU v4 (ADR-E53; math/17 §1; OBS 5.118), from the calibration life's trained model.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_calib5.py --life results/cw_life5_calib --mind_pushing '{...}' \\
      --mind_picking '{...}'

One episode of life per task at MU v2.4's default mental acts (256 robots, the calibration model). Measures, per task:
effort per step (all, and while touching), fractional success averaged over EVERY step (food comes every step, so this
and not the last step's value sets the break-even), and the fingertip force while holding. Then:
  delta0 = 1 / (4 x 250)                 an idle MU starves in about 4 episodes
  k_m    = delta0 / mean effort          effort costs as much as the basal drain (both tasks)
  k_t    = k_m x effort while touching   the default imagination costs about as much as a push
  k_f[t] = (delta0 + k_m effort[t] + k_t) / mean fs[t]   each task breaks even at its own success: food is worth more
                                          where success is rarer (picking), so a young picker can live while it learns
"""
from __future__ import annotations

import argparse, json, os, pickle, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu2 as M                                         # noqa: E402
from step1.external import cw_mu4 as M4                                        # noqa: E402
import cw_pilot as P                                                           # noqa: E402
from cw_life5 import live                                                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--life", default="results/cw_life5_calib")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--out", default="")
    for t in ("pushing", "picking"):
        ap.add_argument(f"--mind_{t}", default="{}")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.backends.cuda.matmul.allow_tf32 = True
    m = M.load_model(os.path.join(a.life, "model.pt"), dev)
    ck = torch.load(os.path.join(a.life, "mind4.pt"), map_location=dev)
    affect = M4.Affect().to(dev); affect.load_state_dict(ck["affect"]); affect.fitted = ck["fitted"]
    bp = M4.BodyParams(**ck["body"]); rng = np.random.default_rng(7); stats = {}
    for t in ("pushing", "picking"):
        pool = CWPool(a.n, {"task_generator_id": t}, P.WORLD)
        body = M4.Body(a.n, bp, invulnerable=True); body.standard()               # measure, do not die
        mind = M4.Mind4(m, dev, a.n, affect=affect, memory=M4.TouchMemory(dk=5), body_p=bp, fixed=True,
                        compile="default", **{**json.loads(getattr(a, f"mind_{t}")), "N": 250, "iters": 3, "elite": 25})
        F, _, sen, st = live(pool, t, mind, body, M4.LifeRecorder(a.n), None, rng, ["P10" if i % 2 else "P10d"
                             for i in range(a.n)], list(range(7_000_000, 7_000_000 + a.n)), 250, 0.0)
        eff = sen[2].sum(1); frc = sen[3]; touch = frc.max(1) > bp.contact_on; held = frc[frc > 1.0]
        stats[t] = dict(effort=float(eff.mean()), effort_touch=float(eff[touch].mean()) if touch.any() else float(eff.mean()),
                        fs_mean=float(F.mean()), fs_last=float(F[:, -1].mean()),
                        grip=float(np.median(held)) if len(held) else float("nan"))
        print(t, json.dumps({k: round(v, 4) for k, v in stats[t].items()}), flush=True)
        pool.close()
    delta0 = 1.0 / (4 * 250)
    e_all = np.mean([s["effort"] for s in stats.values()]); e_touch = np.mean([s["effort_touch"] for s in stats.values()])
    k_m = delta0 / e_all; k_t = k_m * e_touch
    grip = float(np.nanmedian([s["grip"] for s in stats.values()]))
    body = dict(delta0=delta0, k_m=k_m, k_t=k_t, phi_comfort=grip, phi_ref=grip, k_w=0.0008)
    per_task = {t: dict(body, k_f=(delta0 + k_m * s["effort"] + k_t) / max(s["fs_mean"], 1e-3)) for t, s in stats.items()}
    print("PER-TASK BODY " + json.dumps({t: {k: float(f"{v:.6g}") for k, v in b.items()} for t, b in per_task.items()}),
          flush=True)
    if a.out:
        json.dump(dict(stats=stats, body=per_task), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
