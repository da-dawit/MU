"""The object-centric planner on any CausalWorld task's own protocols (ADR-E54): one world model, no task settings.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_objplan_test5.py --model results/cw_objects5/objworld.pt \\
      --task pick_and_place [--protocols P0,...,P11] [--final 50] [--ep 250] [--out results/cw_objects5]

Per step: the task's objects from its own keys (cw_objects), a plan by CEM on the object world model (cw_objplan:
goals matched to blocks as CausalWorld scores them, reach for what must move), the plan's first fingertip move sent.
No emotion, no body, no task-specific settings: what the object-centric model and planner alone can do. Seeds 10,000 i
+ j as every other test, so the numbers pair with them. Results: <out>/objplan_<task>.json (last fractional success
per episode, per protocol).
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_objworld as OW                                    # noqa: E402
from step1.external import cw_objplan as OP                                     # noqa: E402
from step1.external.cw_objects import objects                                   # noqa: E402

PROTOCOLS = [f"P{i}" for i in range(12)]
BENCH = {"pushing", "picking", "pick_and_place", "stacking2"}   # tasks with CausalWorld's benchmark protocols
GOALS = [f"D{i}" for i in range(5)]                             # elsewhere: the default structure, five physics draws
LOW = np.array([-0.5, -0.5, 0.0] * 3, np.float32); HIGH = np.array([0.5, 0.5, 0.5] * 3, np.float32)


def load_model(path, dev):
    ck = torch.load(path, map_location=dev)
    wm = OW.ObjectWorld(K=ck["K"], h=ck["h"], m=ck["m"]).to(dev); wm.load_state_dict(ck["state"]); wm.eval()
    return wm


def run(pool, lay, wm, task, pr, seeds, ep, dev, rng, plan_kw=None, null=False):
    """One protocol's episodes in every world of the pool (or, for a task without protocols, its default structure with
    each world's physics drawn from its seed, pr = 'D<k>'): the last fractional success per world."""
    if pr.startswith("D"):                                 # the default structure (a new goal is another structure,
        pool.reset(); O = pool.rest()                      # with another number of blocks), the robot at its rest pose
        import collect_objects5 as CL                      # as in the benchmark tasks, and every world its own masses
        draws = [CL.physics_draws(lay, 1, np.random.default_rng(s_), ["A" if s_ % 2 else "B"])[0] for s_ in seeds]
        ok, O2 = pool.physics_subset(list(range(len(pool))), draws)              # and frictions, drawn from its seed
        O = np.where(np.asarray(ok, bool)[:, None], O2, O)                       # and set directly (OBS 5.151)
    else:
        O = pool.protocol(task, [pr] * len(pool), seeds)
    fs = np.zeros(len(pool))
    T = lambda x: torch.as_tensor(x, device=dev)
    for t in range(ep):
        ob = objects(O, lay)
        if null:                                           # the floor: a hand that holds still
            A = ob["tips"].reshape(len(O), 9).astype(np.float32)
        else:
            first, _ = OP.plan(wm, T(ob["movable"]), T(ob["fixed"]), T(ob["tips"]), T(ob["goal"][..., 3:6]), rng=rng,
                               **(plan_kw or {}))
            A = np.clip(ob["tips"].reshape(len(O), 9) + first.cpu().numpy(), LOW, HIGH).astype(np.float32)
        O, _, _, I = pool.step(A)
        fs = np.array([i_.get("fractional_success", 0.0) for i_ in I], float)
    return fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/cw_objects5/objworld.pt")
    ap.add_argument("--task", default="pick_and_place")
    ap.add_argument("--protocols", default=",".join(PROTOCOLS))
    ap.add_argument("--final", type=int, default=50)
    ap.add_argument("--ep", type=int, default=250)
    ap.add_argument("--out", default="results/cw_objects5")
    ap.add_argument("--samples", type=int, default=256, help="CEM's imagined plans per step (fewer for many objects)")
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--null", type=int, default=0, help="1: a hand that holds still (the task's floor)")
    a = ap.parse_args()
    from step1.external.cw_client import CWPool
    import cw_pilot as P
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    wm = load_model(a.model, dev)
    pool = CWPool(a.final, {"task_generator_id": a.task}, P.WORLD); lay = pool.describe()
    out_f = os.path.join(a.out, f"{'null' if a.null else 'objplan'}_{a.task}.json")
    res = json.load(open(out_f)) if os.path.exists(out_f) else {}
    rng = np.random.default_rng(0)
    worlds = ([p for p in a.protocols.split(",") if not (a.task == "stacking2" and p == "P3")] if a.task in BENCH
              else GOALS)
    for pr in worlds:
        if pr in res:
            continue
        t0 = time.time()
        seeds = ([10_000 * PROTOCOLS.index(pr) + j for j in range(a.final)] if pr in PROTOCOLS
                 else [3_000_000 + 1_000 * GOALS.index(pr) + j for j in range(a.final)])
        fs = run(pool, lay, wm, a.task, pr, seeds, a.ep, dev, rng,
                 plan_kw=dict(N=a.samples, iters=a.iters, elite=max(8, a.samples // 10)), null=bool(a.null))
        res[pr] = dict(last=[float(x) for x in fs]); json.dump(res, open(out_f, "w"))
        log(f"{a.task} {'null' if a.null else 'objplan'} {pr:4s}: last fs {fs.mean():.3f} | {time.time() - t0:.0f}s")
    pool.close()
    done = [p for p in res if p in PROTOCOLS or p in GOALS]
    log(f"{a.task} objplan: mean last fs {np.mean([np.mean(res[p]['last']) for p in done]):.3f} over {len(done)} protocols")


if __name__ == "__main__":
    main()
