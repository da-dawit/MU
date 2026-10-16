"""Does the object world model understand a task it has never seen? (OBS 5.152; ADR-E54)

  PYTHONPATH=. /venv/main/bin/python scripts/loto_objworld5.py --data results/cw_objects5/play2 \\
      --seen results/cw_objects5/objworld7.pt --out results/cw_objects5/loto.json [--steps 20000]

Violation of expectation (as with infants; voe()): at real moments of held-out play where a block moved under the hand,
2 x 2: the hand there or 40 cm away, the block moving as it did or staying still. Does the model expect a pushed block to
move, an untouched one to stay, and a push not to pull? Shares of moments (0 to 1; "both" needs push and contact).

Leave one task out: for each of the seven tasks, one model learns from the play of the other six only, and is asked to
predict the held-out task's play: its last tenth, the same steps the seven-task model (which saw the task's first nine
tenths) is scored on. Towers' five small blocks in a row, creative_stacked_blocks' 24 in a collapsing stack, general's
five dropped ones: different numbers, sizes and arrangements of objects, the same physics. Reported per task: the
share of the objects' motion each model explains, all steps and lifts, unseen vs seen.
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_objworld5 as TR                                                    # noqa: E402
import cw_objplan_test5 as T                                                    # noqa: E402

TASKS = ["pushing", "picking", "stacking2", "pick_and_place", "towers", "general", "creative_stacked_blocks"]


@torch.no_grad()
def voe(wm, t, n=20000, min_move=0.002, seed=0):
    """Violation of expectation on held-out play t, at moments a block moved > min_move under the hand (2 x 2, as in
    infant studies: hand there or 40 cm away, x the block moving as it did or staying still). Shares of moments where
      push       with the hand there, stillness surprises the model more than the real motion
      contact    with the hand away, that motion surprises it more than stillness
      both       both at once (a model predicting nothing, or anything, cannot pass both)
      direction  with the hand there, the motion reversed (back toward the hand) surprises it more than the real one
    Surprise: the squared error of the predicted displacement."""
    d = t["d"][..., 0:3]; mv = d.norm(dim=-1) > min_move                                   # (S, N)
    idx = torch.nonzero(mv)
    if not len(idx):
        return dict(moments=0)
    idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed))[:n].to(idx.device)]
    s_, k_ = idx[:, 0], idx[:, 1]; ar = torch.arange(len(s_), device=idx.device)
    mov, fix, tips, cmd = t["mov"][s_], t["fix"][s_], t["tips"][s_], t["cmd"][s_]
    obs = d[s_, k_]; still = torch.zeros_like(obs)                                           # (n, 3)
    pred = wm(mov, fix, tips, cmd).mean(0)[ar, k_, 0:3]
    far = tips.clone(); far[..., 0:2] = 0.0; far[..., 2] = 0.40                              # the hand far above
    pred_far = wm(mov, fix, far, torch.zeros_like(cmd)).mean(0)[ar, k_, 0:3]
    e = lambda p_, o_: ((p_ - o_) ** 2).sum(-1)
    push = e(pred, still) > e(pred, obs); contact = e(pred_far, obs) > e(pred_far, still)
    return dict(moments=len(s_), push=float(push.float().mean()), contact=float(contact.float().mean()),
                both=float((push & contact).float().mean()),
                direction=float((e(pred, -obs) > e(pred, obs)).float().mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/cw_objects5/play2")
    ap.add_argument("--seen", default="results/cw_objects5/objworld7.pt")
    ap.add_argument("--out", default="results/cw_objects5/loto.json")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--tasks", default=",".join(TASKS), help="the tasks to hold out, one at a time")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    tr, va = {}, {}
    for task in TASKS:
        tr[task], va[task] = TR.split(TR.load(os.path.join(a.data, f"{task}.npz"), dev))
    seen = T.load_model(a.seen, dev)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for held in a.tasks.split(","):
        if held in res:
            continue
        t0 = time.time()
        wm = TR.train({k: v for k, v in tr.items() if k != held}, a.steps, dev, log=lambda *x: None)
        e_u, l_u = TR.explained(wm, va[held]); e_s, l_s = TR.explained(seen, va[held])
        v_u, v_s = voe(wm, va[held]), voe(seen, va[held])
        res[held] = dict(unseen_motion=e_u, unseen_lifts=l_u, seen_motion=e_s, seen_lifts=l_s, unseen_voe=v_u, seen_voe=v_s)
        json.dump(res, open(a.out, "w"), indent=1)
        f = lambda v: " ".join(f"{k} {v.get(k, float('nan')):.2f}" for k in ("push", "contact", "both", "direction"))
        log(f"{held}: never seen, the model explains {e_u:.0%} of its motion ({l_u:.0%} of lifts); having seen it, "
            f"{e_s:.0%} ({l_s:.0%}) | surprise at the impossible, unseen: {f(v_u)}; seen: {f(v_s)} "
            f"({v_u['moments']} moments) | {time.time() - t0:.0f}s")
    log("mean over tasks: unseen %.0f%%, seen %.0f%%" % (100 * np.mean([r["unseen_motion"] for r in res.values()]),
                                                       100 * np.mean([r["seen_motion"] for r in res.values()])))


if __name__ == "__main__":
    main()
