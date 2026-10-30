"""How high may a hand close on each thing, as MU sees it (a diagnosis only, OBS 5.248)? For each task's first goals:
the thing's point, its top as seen closely from above (mw_see, MU_GRASP_SEEN=1), and the grasp's reach above the point
(mw_motor.grasp_top: at least +4 cm, at most +10 cm).

  MU_GRASP_SEEN=1 PYTHONPATH=. python scripts/probe_mw_seen_top.py [--tasks a-v3,b-v3] [--goals 3]
Default: the development split's test tasks and ML45's test tasks.
"""
import argparse, os, sys, warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
import numpy as np                                                                 # noqa: E402

from step1.external import mw_mind as MM                                           # noqa: E402
from step1.external.mw_motor import grasp_top                                     # noqa: E402
from step1.external.mw_pool import MWPool                                          # noqa: E402
from step1.external.mw_see import SeenMap                                          # noqa: E402
from dev_eval_mw import DEV_TEST                                                   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=None); ap.add_argument("--goals", type=int, default=3)
    a = ap.parse_args()
    import metaworld.env_dict as E
    tasks = a.tasks.split(",") if a.tasks else DEV_TEST + list(E.ML45_V3["test"])
    assert os.environ.get("MU_GRASP_SEEN") == "1", "run with MU_GRASP_SEEN=1"
    for task in tasks:
        out = []
        for seed in range(a.goals):
            pool = MWPool(1, task, seed=seed, goal_hidden=True); pool.reset([seed]); u = pool.envs[0].unwrapped
            for _ in range(30):                                     # the scene settles (a falling lid)
                pool.step_one(0, np.array([0.0, 0.0, 0.0, -1.0]))
            P = [MM._pos(u, j) for j in range(pool.layout.n_obj)]
            seen = SeenMap.look(pool, 0, things=P)
            out.append([(round(float(seen.thing(k)[0][2]), 3), round(float(seen.top(k)), 3), grasp_top(seen, k))
                        for k in range(len(P))])
            pool.close()
        print(f"{task:26s} " + " | ".join("; ".join(f"point {z:.3f} top {t:.3f} reach +{r:.2f}" for z, t, r in g) for g in out),
              flush=True)


if __name__ == "__main__":
    main()
