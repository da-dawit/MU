"""Rollout GIFs of the general mind (ADR-E54): the object world model and its planner, on any CausalWorld task.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_objplan_rollouts5.py --model results/cw_objects5/objworld7.pt \\
      --tasks towers,general,creative_stacked_blocks [--solid 1 --reach surface --synergy 1] [--out <dir>]

Each task shows three of its test worlds side by side, set up exactly as scored (cw_objplan_test5.start): P0, P6 and
P11 for a task with benchmark protocols, D0-D2 (the default structure, physics drawn from the seed, the robot at rest)
for one without; world j = 0, unselected. Each frame: CausalWorld's fractional success, and how far the goals are from
the blocks matched to them (the planner's own goal cost, summed in cm), so progress shows before success does.
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np
import torch
from PIL import ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external.cw_objects import objects                                  # noqa: E402
from step1.external import cw_objplan as OP                                    # noqa: E402
import cw_pilot as P                                                           # noqa: E402
import cw_objplan_test5 as T                                                   # noqa: E402
from cw_rollouts import frames_of, caption, grid, save_gif, H                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/cw_objects5/objworld7.pt")
    ap.add_argument("--tasks", default="towers,general,creative_stacked_blocks")
    ap.add_argument("--out", default="results/cw_objects5/rollouts")
    ap.add_argument("--ep", type=int, default=250)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--solid", type=int, default=0)
    ap.add_argument("--reach", default="centre", choices=["centre", "surface", "hand", "beside"])
    ap.add_argument("--synergy", type=int, default=0)
    ap.add_argument("--hand", default="", help="a learned body (train_hand5.py): imagined tips move as it predicts")
    ap.add_argument("--members", default="mean", choices=["mean", "each"], help="each: a trajectory per model member (PETS)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wm = T.load_model(a.model, dev); rng = np.random.default_rng(0)
    kw = dict(N=a.samples, elite=max(8, a.samples // 10), solid_tips=bool(a.solid), reach=a.reach,
              synergy=bool(a.synergy), hand=T.load_hand(a.hand, dev), members=a.members)
    name = "general mind" + (" + learned hand" if a.hand else "")
    summary = {}
    for task in a.tasks.split(","):
        t0 = time.time()
        worlds = ["P0", "P6", "P11"] if task in T.BENCH else ["D0", "D1", "D2"]
        seeds = [10_000 * T.PROTOCOLS.index(w) if w in T.PROTOCOLS else 3_000_000 + 1_000 * T.GOALS.index(w)
                 for w in worlds]
        pool = CWPool(len(worlds), {"task_generator_id": task}, P.WORLD); lay = pool.describe()
        O = T.start(pool, lay, task, worlds, seeds)
        per = [[] for _ in worlds]; fs = np.zeros(len(worlds))
        for t in range(a.ep):
            O, _, _, I = pool.step(T.act(wm, O, lay, dev, rng, kw))
            fs = np.array([i_.get("fractional_success", 0.0) for i_ in I], float)
            if t % a.every and t != a.ep - 1:
                continue
            ob = objects(O, lay)
            gc = OP.goal_cost(torch.as_tensor(ob["movable"][..., 3:6]), torch.as_tensor(ob["goal"][..., 3:6])).numpy()
            for k, fr in enumerate(frames_of(pool)):
                im = caption(fr, f"{name}: {task} {worlds[k]}, t {t * 0.04:.1f}s", float(fs[k]))
                d = ImageDraw.Draw(im, "RGBA")
                d.rectangle([0, H - 16, 220, H], fill=(255, 255, 255, 215))
                d.text((6, H - 14), f"goals' distance to their blocks {gc[k] * 100:.1f} cm", fill=(40, 40, 120),
                       font=ImageFont.load_default())
                per[k].append(im)
        pool.close()
        path = os.path.join(a.out, f"{task}_general_mind{a.tag}.gif")
        save_gif(grid(per, cols=3), path)
        summary[task] = {w: round(float(f), 3) for w, f in zip(worlds, fs)}
        print(time.strftime("%H:%M:%S"), f"{task}: final fs {summary[task]} -> {path} ({time.time() - t0:.0f}s)",
              flush=True)
    json.dump(summary, open(os.path.join(a.out, f"rollouts_general_mind{a.tag}.json"), "w"))


if __name__ == "__main__":
    main()
