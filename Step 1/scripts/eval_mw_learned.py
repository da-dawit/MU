"""Does MU's mind work on the Sawyer with its own learned models in place of the simulator? (ADR-E64; on the box)
  PYTHONPATH=. python scripts/eval_mw_learned.py --models results/mw_learn --mind results/mw_learn/data/mind.pkl \
      --part predict,probe [--tasks <dev-test>] [--seeds 4]          # questions 1 and 2, minutes
  PYTHONPATH=. python scripts/eval_mw_learned.py ... --part dev --tasks assembly-v3,hammer-v3   # question 3, per task

The ten development tasks (DEV_TEST: never played, never practised) are the scenes:
1. predict: how much of the objects' motion, and of the hand's departure from its commands, the learned models explain
   in scenes MU never played (its own play there, recorded first), against predicting no motion / exact obedience;
2. probe: the structure read by imagined experiments in the learned models (mw_imagine) against the simulator's own
   reading (mw_probe), scene by scene: agreement on each thing's kind (free, constrained, fixed) and on lifting; how
   often the models' members agree ("sure"), and how right they are when they do;
3. dev: the development split with the goal hidden, by the meta-test protocol, MU seeing through its learned models
   (real experiments when they are unsure, counted); dev_oracle: the same mind seeing through the simulator, for the
   comparison on the same box (OBS 5.166: 0.68 on the Mac, from another play).
Each part writes a json into --out.
"""
from __future__ import annotations

import argparse, copy, json, os, pickle, sys, time, warnings
import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import mw_mind as MM                                         # noqa: E402
from step1.external import mw_imagine as MI                                      # noqa: E402
from step1.external import mw_objects as MO                                      # noqa: E402
from step1.external.cw_objworld import ObjectWorld, HandWorld, delta_objects     # noqa: E402
from step1.external.mw_feel import Feel                                          # noqa: E402
from step1.external.mw_pool import MWPool                                        # noqa: E402
from step1.external.mw_probe import probe_world                                  # noqa: E402
from step1.external.mw_record import Record                                      # noqa: E402

DEV_TEST = ['assembly-v3', 'button-press-v3', 'button-press-wall-v3', 'disassemble-v3', 'faucet-open-v3', 'hammer-v3',
            'handle-pull-side-v3', 'pick-out-of-hole-v3', 'pick-place-wall-v3', 'stick-push-v3']


def load_models(d):
    o, h = torch.load(os.path.join(d, "objworld.pt"), map_location="cpu"), torch.load(os.path.join(d, "hand.pt"),
                                                                                     map_location="cpu")
    wm = ObjectWorld(K=o["K"], h=o["h"], m=o["m"]); wm.load_state_dict(o["state"]); wm.eval()
    hw = HandWorld(K=h["K"], h=h["h"], m=h["m"]); hw.load_state_dict(h["state"]); hw.eval()
    return wm, hw


def kind(g, k):
    mob = next((x for x in ("constrained", "free", "fixed") if g.has(x, k)), "none")
    return mob, g.has("liftable", k)


@torch.no_grad()
def predict(wm, hw, tasks, log):
    out = {}
    for j, task in enumerate(tasks):
        pool = MWPool(1, task, seed=3000 + j); rec = Record(); pool.recorder = rec; pool.reset([3000 + j])
        MM.play(pool, [0]); pool.close()
        for n, d in rec.arrays().items():
            T = {k: torch.as_tensor(v) for k, v in d.items()}
            dd = delta_objects(T["mov"], T["mov2"]); pred = wm(T["mov"], T["fix"], T["tips"], T["cmd"]).mean(0)
            obj = 1 - float(((pred[..., 0:3] - dd[..., 0:3]) ** 2).sum() / max(float((dd[..., 0:3] ** 2).sum()), 1e-12))
            dt = T["tips2"] - T["tips"]; pt = hw(T["mov"], T["fix"], T["tips"], T["cmd"]).mean(0)
            miss = dt - T["cmd"].view(-1, 3, 3)                             # the hand's departure from its commands
            hand = 1 - float(((pt - dt) ** 2).sum() / max(float((miss ** 2).sum()), 1e-12))
            out[task] = dict(transitions=len(d["cmd"]), objects_explained=obj, hand_explained=hand)
            log(f"predict {task}: objects' motion explained {obj:.0%}, the hand's departure from commands {hand:.0%} "
                f"({len(d['cmd'])} steps of its play there)")
    return out


def probe(wm, hw, tasks, seeds, log):
    rows = []
    for task in tasks:
        for s in range(seeds):
            pool = MWPool(1, task, seed=s); O, S = pool.reset([s]); ob = MO.objects(O, S, n_obj=pool.layout.n_obj)
            gl, sure, _ = MI.probe_learned(wm, hw, ob["movable"][0], ob["tips"][0]); go = probe_world(pool, 0)
            for k in range(go.n):
                rows.append(dict(task=task, seed=s, thing=k, oracle=kind(go, k), learned=kind(gl, k), sure=bool(sure)))
            pool.close()
    agree = [r["oracle"] == r["learned"] for r in rows]; sure = [r["sure"] for r in rows]
    right_sure = [a for a, s_ in zip(agree, sure) if s_]
    res = dict(things=len(rows), agree=float(np.mean(agree)), sure=float(np.mean(sure)),
               agree_when_sure=float(np.mean(right_sure)) if right_sure else None, rows=rows)
    log(f"probe: imagined structure agrees with the simulator's on {res['agree']:.0%} of {len(rows)} things; the models "
        f"were sure on {res['sure']:.0%}, and right on {res['agree_when_sure'] if res['agree_when_sure'] is not None else 'n/a'} "
        f"of those")
    return res


def dev(wm, hw, mind, tasks, seeds, log, adapt=10, evals=3, oracle=False):
    out = {}
    for task in tasks:
        v, real = [], 0
        for s in range(seeds):
            m = MM.MWMind(copy.deepcopy(mind[0]), copy.deepcopy(mind[1])); m.models = None if oracle else (wm, hw)
            pool = MWPool(1, task, seed=s, goal_hidden=True); pool.reset([s]); pool.hold_task(); feel = None
            for e in range(adapt):
                O, _ = pool.reset([s]); feel = feel or Feel(pool.layout.n_obj); m.live(pool, 0, feel, O[0], felt_reward=True)
            for e in range(evals):
                O, _ = pool.reset([s]); v.append(int(m.live(pool, 0, feel, O[0], felt_reward=False)["success"]))
            real += m.real_steps; pool.close()
        out[task] = dict(success=v, rate=float(np.mean(v)), real_experiment_steps=int(real))
        log(f"dev {task}: {sum(v)}/{len(v)} with the goal hidden, seeing through "
            f"{'the simulator (the oracle stand-in)' if oracle else 'the learned models'} "
            f"({real} steps of real experiments where they were unsure)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="folder with objworld.pt and hand.pt")
    ap.add_argument("--mind", default=None, help="the mind (memory, gut) after play and practice: collect_mw.py")
    ap.add_argument("--part", default="predict,probe")
    ap.add_argument("--tasks", default=",".join(DEV_TEST))
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--out", default="results/mw_learn")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); tasks = a.tasks.split(",")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    wm, hw = load_models(a.models); tag = tasks[0] if len(tasks) == 1 else "all"
    for part in a.part.split(","):
        t0 = time.time()
        if part == "predict":
            res = predict(wm, hw, tasks, log)
        elif part == "probe":
            res = probe(wm, hw, tasks, a.seeds, log)
        elif part in ("dev", "dev_oracle"):
            with open(a.mind, "rb") as f:
                mind = pickle.load(f)
            res = dev(wm, hw, mind, tasks, a.seeds, log, oracle=part == "dev_oracle")
        else:
            raise SystemExit(f"unknown part {part}")
        with open(os.path.join(a.out, f"eval_{part}_{tag}.json"), "w") as f:
            json.dump(res, f, indent=1, default=str)
        log(f"{part} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
