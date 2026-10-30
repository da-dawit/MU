"""Where can the Sawyer hold a thing? A probe of the grasp's height (a diagnosis only, OBS 5.245): for each height of
the pads against the thing's point, grasp it, lift it and carry it to a point 15 cm above where it lay (the verbs of
mw_grammar with a fixed way, no mind), and say whether it was held there.

  PYTHONPATH=. python scripts/probe_mw_grasp_height.py [--tasks box-close-v3,pick-place-v3] [--seeds 5]

Per task and height: the share of tries that lifted the thing 4 cm, that still held it at the end (4 cm up, within
3 cm of the point), and the verbs' ending events. The designed policy of box-close closes on the lid's handle, 8 cm
above the lid's point; mw_motor lets a learned grasp close only between -2 and +4 cm (OFF_Z).
"""
import argparse, collections, os, sys, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np                                                                 # noqa: E402

from step1.external import mw_mind as MM                                           # noqa: E402
from step1.external.mw_motor import frame                                         # noqa: E402
from step1.external.mw_pool import MWPool                                          # noqa: E402

HEIGHTS = (-0.01, 0.02, 0.04, 0.06, 0.07, 0.08, 0.09, 0.10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="box-close-v3,pick-place-v3")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=200)
    a = ap.parse_args()
    sentence = [("grasp", "target"), ("lift", "target"), ("carry", "target")]
    for task in a.tasks.split(","):
        print(f"== {task}")
        for hz in HEIGHTS:
            lifted = kept = 0; ev = collections.Counter()
            for seed in range(a.seeds):
                pool = MWPool(1, task, seed=seed, goal_hidden=False); pool.reset([seed]); u = pool.envs[0].unwrapped
                for _ in range(40):                          # the scene settles first (box-close's lid falls
                    pool.step_one(0, np.array([0.0, 0.0, 0.0, -1.0]))   # onto the table after a reset)
                p0 = MM._pos(u, 0).copy(); goal = p0 + np.array([0.0, 0.0, 0.15])
                th = dict(off=np.array([0.0, 0.0, hz]), clear=0.06)
                F = frame(p0, pool.body)
                top = [p0[2]]
                step = pool.step_one

                def rec(i, act):
                    o = step(i, act); top.append(MM._pos(u, 0)[2]); return o
                pool.step_one = rec
                dd, n, first, ex = MM._try_real(pool, 0, sentence, goal, a.steps, theta=th, F=F)
                del pool.step_one
                p1 = MM._pos(u, 0)
                lifted += max(top) - p0[2] > 0.04
                kept += (p1[2] - p0[2] > 0.04) and np.linalg.norm(p1 - goal) < 0.03
                ev.update(ex.events[0][-1:] or ["(none)"])
                pool.close()
            print(f"   pads at {hz:+.2f} m: lifted {lifted}/{a.seeds}, held at the point {kept}/{a.seeds}; "
                  f"ends: {dict(ev)}", flush=True)


if __name__ == "__main__":
    main()
