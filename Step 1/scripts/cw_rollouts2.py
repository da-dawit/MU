"""Rollout GIFs of MU v2.1/v3 on CausalWorld's own protocols (OBS 5.87-5.88).

  PYTHONPATH=. /venv/main/bin/python scripts/cw_rollouts2.py --model results/cw_mu2/model.pt --out results/cw_mu2/rollouts
      [--memory results/cw_mu3/memory.pt]

Four worlds, each the first test episode of its protocol (seed 10_000*i, the same world MU was scored on):
P0 the default task, P5 a new goal (space A), P6 never-seen cube and goal positions (space B), P11 never-seen
everything (space B: positions or sizes, masses, frictions, the fingers' own masses). Grid: MU by imagination.
Side by side: the random explorer MU started as vs MU, on the same worlds. Captions carry CausalWorld's fractional success.
"""
from __future__ import annotations

import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu2 as M2                                        # noqa: E402
import cw_pilot as P                                                           # noqa: E402
from cw_rollouts import frames_of, caption, grid, save_gif, W, H                # noqa: E402

WORLDS = [("P0", 0, "P0 default task"), ("P5", 50_000, "P5 new goal (A)"), ("P6", 60_000, "P6 unseen positions (B)"),
          ("P11", 110_000, "P11 unseen everything (B)")]


def episode(pool, policy, observe, title, every=2, bench="pushing"):
    O = pool.protocol(bench, [w[0] for w in WORLDS], [w[1] for w in WORLDS])
    per = [[] for _ in WORLDS]
    for t in range(P.EP):
        act = policy(O); O2, _, _, I = pool.step(act)
        if observe is not None:
            observe(O, act, O2)
        O = O2; fs = [i["fractional_success"] for i in I]
        if t % every == 0 or t == P.EP - 1:
            for k, fr in enumerate(frames_of(pool)):
                per[k].append(caption(fr, f"{title}: {WORLDS[k][2]}, t = {t * 0.04:.1f} s", fs[k]))
    return per, fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/cw_mu2/model.pt")
    ap.add_argument("--out", default="results/cw_mu2/rollouts")
    ap.add_argument("--memory", default="")
    ap.add_argument("--mind", default="{}", help="JSON keyword arguments for the Mind (how MU acts)")
    ap.add_argument("--task", default="pushing")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.model, map_location=dev)
    m = M2.BodyWorld(dz=ck.get("dz", M2.DZ), split=bool(ck.get("split", False))).to(dev); m.load_state_dict(ck["model"])
    pool = CWPool(len(WORLDS), {"task_generator_id": a.task}, P.WORLD)
    if a.memory:
        from step1.external import cw_mu3 as M3
        mem = M3.PlanMemory(dev, M3.DK_BASE + m.dz); mem.load(torch.load(a.memory, map_location=dev))
        mind = M3.Mind3(m, dev, len(WORLDS), memory=mem, write=False); tag = "MU v3"
    else:
        mind = M2.Mind(m, dev, len(WORLDS), **json.loads(a.mind)); tag = "MU"
    mu, fs_mu = episode(pool, mind.act, mind.observe, tag, bench=a.task)
    save_gif(grid(mu), os.path.join(a.out, "mu_protocols_grid.gif"))
    rng = np.random.default_rng(1)
    ex, fs_ex = episode(pool, lambda O: P.explore_action(O, rng), None, "before learning", bench=a.task)
    for k in (0, 3):
        save_gif(grid([ex[k], mu[k]], cols=2), os.path.join(a.out, f"before_after_{WORLDS[k][0]}.gif"))
    print("final fractional success:", {w[0]: round(f, 2) for w, f in zip(WORLDS, fs_mu)}, "| random explorer:",
          {w[0]: round(f, 2) for w, f in zip(WORLDS, fs_ex)})
    pool.close()


if __name__ == "__main__":
    main()
