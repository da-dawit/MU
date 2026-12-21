"""How well hand models know the fingertips on a play's held-out tenth, over all steps and while a block rises
(carried by the hand), against the kinematic hand (the tips go where commanded) (OBS 5.281).

  PYTHONPATH=. /venv/main/bin/python scripts/eval_hand5.py --hands a.pt,b.pt --names orig,grasp \\
      --data results/cw5_grasp/grasp/G_s0 --tasks picking,pick_and_place [--out x.json]

Also each model's mean predicted rise of the gripping fingertips over the real one while a block rises more than
1 mm a step (1.00: the hand carries the block as it really does; below: imagination's hand lags behind the lift).
"""
from __future__ import annotations

import argparse, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cw_objplan_test5 as T                                                    # noqa: E402
import train_hand5 as TH                                                        # noqa: E402


@torch.no_grad()
def judge(hm, t, batch=4096):
    err = base = err_r = base_r = 0.0; up_p = up_y = 0.0
    for i in range(0, len(t["mov"]), batch):
        s = slice(i, i + batch)
        p = hm(t["mov"][s], t["fix"][s], t["tips"][s], t["cmd"][s]).mean(0); y = t["dt"][s]; kin = t["cmd"][s].view(-1, 3, 3)
        e, b = ((p - y) ** 2).sum((-1, -2)), ((kin - y) ** 2).sum((-1, -2))
        rise = (t["mov2"][s][..., 5] - t["mov"][s][..., 5]).max(-1).values > 0.001
        err += float(e.sum()); base += float(b.sum()); err_r += float(e[rise].sum()); base_r += float(b[rise].sum())
        if rise.any():                                     # the fingertips that rise with it: those rising in reality
            yz, pz = y[rise][..., 2], p[rise][..., 2]; up = yz > 0.0005
            up_p += float(pz[up].sum()); up_y += float(yz[up].sum())
    return dict(all=1 - err / max(base, 1e-12), rising=(1 - err_r / base_r) if base_r > 0 else float("nan"),
                carried=up_p / up_y if up_y > 0 else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", required=True); ap.add_argument("--names", default="")
    ap.add_argument("--data", required=True); ap.add_argument("--tasks", default="picking,pick_and_place")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = a.hands.split(","); names = a.names.split(",") if a.names else paths
    hands = [T.load_hand(p, dev) for p in paths]; res = {}
    for task in a.tasks.split(","):
        f = os.path.join(a.data, f"{task}.npz")
        if not os.path.exists(f):
            continue
        t = TH.load(f, dev); t["mov2"] = torch.as_tensor(np.load(f)["mov2"], device=dev)
        _, va = TH.split(t)
        res[task] = {}
        for nm, hm in zip(names, hands):
            r = judge(hm, va); res[task][nm] = r
            print(f"{task}, {nm}: explains {r['all']:.0%} of the tips' departure from their commands, {r['rising']:.0%} "
                  f"while a block rises; the rising tips' predicted rise {r['carried']:.2f} of the real", flush=True)
    if a.out:
        json.dump(dict(hands=dict(zip(names, paths)), data=a.data, results=res), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
