"""How well world models foresee a play's held-out tenth, one step and k steps ahead (OBS 5.281).

  PYTHONPATH=. /venv/main/bin/python scripts/eval_objworld5.py --models a.pt,b.pt --names old,new \\
      --data results/cw5_grasp/G_s0 --tasks picking,pick_and_place [--k 20] [--n 64] [--ep 250] [--out x.json]

A play's record holds one row a step and world, episode after episode (n worlds, ep steps). Its last tenth (the rows
train_objworld5.py holds out) is the test. One step: the share of the objects' motion each model explains (1 - its
squared error over that of predicting no motion), over all steps and over the steps an object rose more than 1 mm, as
train_objworld5 reports. k steps: from a step, the model is rolled forward k steps on the recorded fingertips and
commands (the hand as it was), its own objects fed back as imagination feeds them; the share of the objects' k-step
displacement it explains, over all windows and over the windows in which an object rose 2 cm or more (a lift held:
what MU's imagination has to foresee, OBS 5.280), and in those the model's rise over the real one. --k takes several
horizons. Windows are drawn at random (seeded by the horizon), the same for every model.
"""
from __future__ import annotations

import argparse, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_objworld as OW                                    # noqa: E402
import cw_objplan_test5 as T                                                    # noqa: E402
import train_objworld5 as TR                                                    # noqa: E402


@torch.no_grad()
def k_step(wm, t, starts, k, n, batch=2048):
    """1 - SSE / SSE(no motion) of the objects' k-step displacement, over all windows and over lifts (an object rose
    2 cm or more over the window). starts: row indices of windows' first steps (all within one episode)."""
    err = base = err_l = base_l = rise_p = rise_y = 0.0
    for i in range(0, len(starts), batch):
        s = torch.as_tensor(starts[i:i + batch], device=t["mov"].device)
        m = t["mov"][s].clone(); m0 = m[..., 3:6].clone()
        for j in range(k):
            r = s + j * n
            m = OW.step_objects(m, wm(m, t["fix"][r], t["tips"][r], t["cmd"][r]).mean(0))
        y = t["mov2"][s + (k - 1) * n][..., 3:6] - m0; p = m[..., 3:6] - m0
        e, b = ((p - y) ** 2).sum(-1), (y ** 2).sum(-1)
        lift = y[..., 2] > 0.02
        err += float(e.sum()); base += float(b.sum()); err_l += float(e[lift].sum()); base_l += float(b[lift].sum())
        rise_p += float(p[..., 2][lift].sum()); rise_y += float(y[..., 2][lift].sum())
    return (1 - err / max(base, 1e-12), (1 - err_l / base_l) if base_l > 0 else float("nan"),
            rise_p / rise_y if rise_y > 0 else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True); ap.add_argument("--names", default="")
    ap.add_argument("--data", required=True); ap.add_argument("--tasks", default="picking,pick_and_place")
    ap.add_argument("--k", default="20", help="horizons (comma list)"); ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--ep", type=int, default=250); ap.add_argument("--windows", type=int, default=20000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = a.models.split(","); names = a.names.split(",") if a.names else paths
    models = [T.load_model(p, dev) for p in paths]
    res = {}
    for task in a.tasks.split(","):
        f = os.path.join(a.data, f"{task}.npz")
        if not os.path.exists(f):
            continue
        t = TR.load(f, dev); t["mov2"] = torch.as_tensor(np.load(f)["mov2"], device=dev)
        rows = len(t["mov"]); per_ep = a.n * a.ep; assert rows % per_ep == 0, (rows, per_ep)
        n_ep = rows // per_ep; held = list(range(int(n_ep * 0.9), n_ep)) or [n_ep - 1]   # the held-out tenth: whole
        cut = int(rows * 0.9)                                                               # episodes from it
        va = {k_: v[cut:] for k_, v in t.items()}
        res[task] = {}
        for name, wm in zip(names, models):
            e1, e1l = TR.explained(wm, va)
            res[task][name] = dict(one_step=e1, one_step_lifts=e1l)
            line = f"{task}, {name}: one step {e1:.0%} of the motion, {e1l:.0%} of lifts"
            for k in (int(x) for x in a.k.split(",")):
                rng = np.random.default_rng(k)                  # the same windows for every model
                e_ = rng.choice(held, a.windows); st = rng.integers(0, a.ep - k + 1, a.windows); w_ = rng.integers(0, a.n, a.windows)
                starts = (e_ * per_ep + st * a.n + w_).astype(np.int64); starts = starts[starts >= cut]
                ek, ekl, ratio = k_step(wm, t, starts, k, a.n)
                res[task][name][f"k{k}"] = dict(all=ek, lifts=ekl, rise_ratio=ratio, windows=int(len(starts)))
                line += f"; {k} steps {ek:.0%} of the displacement, {ekl:.0%} of lifts held (rise {ratio:.2f} of the real)"
            print(line, flush=True)
    if a.out:
        json.dump(dict(models=dict(zip(names, paths)), data=a.data, k=a.k, results=res), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
