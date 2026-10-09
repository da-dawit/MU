"""Watch MU fail (OBS 5.92): find development worlds where MU ends far from the goal and film it there.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_watch.py --model results/cw_mu2/model.pt --out results/cw_mu2/watch [--mind '{}']

Runs MU on 64 development worlds (32 P10 + 32 P10d, seeds 900,000+; the same as cw_tune.py), then replays the four worst
in four rendered simulators with the same seeds. Captions: fractional success and the cube's distance to the goal.
"""
from __future__ import annotations

import argparse, json, os, sys
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu as M1                                         # noqa: E402
from step1.external import cw_mu2 as M                                         # noqa: E402
import cw_pilot as P                                                           # noqa: E402
from cw_rollouts import frames_of, grid, save_gif, W                           # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/cw_mu2/model.pt")
    ap.add_argument("--out", default="results/cw_mu2/watch")
    ap.add_argument("--mind", default="{}")
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.model, map_location=dev)
    m = M.BodyWorld(dz=ck.get("dz", M.DZ), split=bool(ck.get("split", False))).to(dev); m.load_state_dict(ck["model"])
    kw = json.loads(a.mind)
    names = ["P10" if i % 2 else "P10d" for i in range(a.n)]; seeds = [900_000 + i for i in range(a.n)]
    pool = CWPool(a.n, P.TASK, P.WORLD); mind = M.Mind(m, dev, a.n, compile="default", **kw)
    O = pool.protocol("pushing", names, seeds); O0 = O.copy()
    for t in range(P.EP):
        act = mind.act(O); O2, _, _, I = pool.step(act); mind.observe(O, act, O2); O = O2
    fs = np.array([i["fractional_success"] for i in I]); err = np.linalg.norm(O[:, M1.CPOS] - O[:, M1.GPOS], axis=1)
    start = np.linalg.norm(O0[:, M1.CPOS] - O0[:, M1.GPOS], axis=1)
    pool.close()
    worst = np.argsort(fs)[:4]
    json.dump({"fs": fs.tolist(), "final_err": err.tolist(), "start_err": start.tolist(), "worst": worst.tolist()},
              open(os.path.join(a.out, "worlds.json"), "w"))
    print("mean fs %.3f | worst:" % fs.mean(), [(int(i), names[i], round(float(fs[i]), 2), round(float(start[i]) * 100, 1),
                                                 round(float(err[i]) * 100, 1)) for i in worst], "(index, protocol, fs, start cm, end cm)")
    pool = CWPool(4, P.TASK, P.WORLD); mind = M.Mind(m, dev, 4, **kw)
    O = pool.protocol("pushing", [names[i] for i in worst], [seeds[i] for i in worst])
    per = [[] for _ in range(4)]; f = ImageFont.load_default()
    for t in range(P.EP):
        act = mind.act(O); O2, _, _, I = pool.step(act); mind.observe(O, act, O2); O = O2
        if t % 2 == 0 or t == P.EP - 1:
            e = np.linalg.norm(O[:, M1.CPOS] - O[:, M1.GPOS], axis=1)
            for k, fr in enumerate(frames_of(pool)):
                im = Image.fromarray(fr); d = ImageDraw.Draw(im, "RGBA"); d.rectangle([0, 0, W, 30], fill=(255, 255, 255, 215))
                d.text((6, 4), f"world {worst[k]} ({names[worst[k]]}), t = {t * 0.04:.1f} s, jumps {mind.log['jumps']}", fill=(10, 10, 10), font=f)
                d.text((6, 17), f"fractional success {I[k]['fractional_success']:.2f}, cube {e[k] * 100:.1f} cm from goal", fill=(90, 90, 90), font=f)
                per[k].append(im)
    save_gif(grid(per), os.path.join(a.out, "worst4.gif"))
    print("replayed fs:", [round(i["fractional_success"], 2) for i in I])
    pool.close()


if __name__ == "__main__":
    main()
