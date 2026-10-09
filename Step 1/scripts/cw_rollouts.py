"""Rollout GIFs of MU on CausalWorld (OBS 5.84): the TriFinger robot pushing the cube to its goal by imagination.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_rollouts.py [--model results/cw_pilot/model.pt] [--out results/cw_pilot/rollouts]

Four robots on fresh cube/goal layouts (CausalWorld's space A): (1) "mu_imagination_grid.gif": MU acting by imagination with
its learned body-and-world model; (2) "before_after.gif": on the same layouts, the random explorer MU started as (left) vs
MU after learning (right). Frames are rendered with the goal silhouette (green) by PyBullet's software renderer; each frame
is captioned with CausalWorld's own fractional_success at that moment.
"""
from __future__ import annotations

import argparse, os, sys
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu as M                                          # noqa: E402
import cw_pilot as P                                                           # noqa: E402

W, H = 320, 240


def frames_of(pool):
    out = pool.call_all("render", [[W, H]] * len(pool))
    return [np.frombuffer(b, np.uint8).reshape(h, w, 3) for (w, h, b) in out]


def caption(img, title, fs):
    im = Image.fromarray(img); d = ImageDraw.Draw(im, "RGBA"); f = ImageFont.load_default()
    d.rectangle([0, 0, W, 30], fill=(255, 255, 255, 215)); d.text((6, 4), title, fill=(10, 10, 10), font=f)
    col = (30, 150, 90) if fs > 0.9 else (150, 120, 40) if fs > 0.3 else (90, 90, 90)
    d.text((6, 17), f"fractional success {fs:.2f}" + ("  SOLVED" if fs > 0.9 else ""), fill=col, font=f)
    return im


def episode(pool, layouts, policy, title, every=2):
    O = pool.reset(); ok, O = pool.intervene(layouts)
    per = [[] for _ in range(len(pool))]; fs = np.zeros(len(pool))
    for t in range(P.EP):
        O, R, D, I = pool.step(policy(O)); fs = np.array([i["fractional_success"] for i in I])
        if t % every == 0 or t == P.EP - 1:
            for k, fr in enumerate(frames_of(pool)):
                per[k].append(caption(fr, f"{title} - robot {k + 1}, t = {t * 0.04:.1f} s", fs[k]))
    return per, fs


def grid(per, cols=2):
    n = len(per[0]); rows = (len(per) + cols - 1) // cols; out = []
    for i in range(n):
        im = Image.new("RGB", (cols * W + (cols - 1) * 6, rows * H + (rows - 1) * 6), (250, 250, 248))
        for k, seq in enumerate(per):
            im.paste(seq[min(i, len(seq) - 1)], ((k % cols) * (W + 6), (k // cols) * (H + 6)))
        out.append(im)
    return out


def save_gif(frames, path, ms=60):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=True)
    frames[-1].save(path.replace(".gif", "_end.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/cw_pilot/model.pt")
    ap.add_argument("--out", default="results/cw_pilot/rollouts")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = M.Ensemble().to(dev); model.load_state_dict(torch.load(a.model, map_location=dev)); model.eval()
    pool = CWPool(4, P.TASK, P.WORLD)
    layouts = P.random_layout(np.random.default_rng(a.seed), 4)
    imag = M.Imagination(model, dev)
    mu, fs_mu = episode(pool, layouts, imag.plan, "MU (imagination)")
    save_gif(grid(mu), os.path.join(a.out, "mu_imagination_grid.gif"))
    rng = np.random.default_rng(1)
    ex, fs_ex = episode(pool, layouts, lambda O: P.explore_action(O, rng), "before learning (random explorer)")
    pairs = [[ex[k][i] for i in range(len(ex[k]))] for k in range(4)]
    for k in range(2):                                                         # robots 1-2: before (left) vs after (right)
        save_gif(grid([ex[k], mu[k]], cols=2), os.path.join(a.out, f"before_after_robot{k + 1}.gif"))
    print("final fractional success — MU:", np.round(fs_mu, 2).tolist(), "| random explorer:", np.round(fs_ex, 2).tolist())
    pool.close()


if __name__ == "__main__":
    main()
