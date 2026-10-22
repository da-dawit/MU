"""The parent shows the child where things go, in the training tasks (mw_see.GoalPlaces, OBS 5.181):
  ~/.venvs/igen_mw/bin/python scripts/teach_places_mw.py --out <places.pkl> [--goals 6] [--train dev|all]

For each training task (never a development-split or test task with --train dev) and a few of its goals, the parent
points to where the goal is; the child keeps how that place looked, from above, against how other places of the same
scene looked. Nothing else of the task is kept.
"""
import argparse, os, pickle, sys, time, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                                                               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--goals", type=int, default=6)
    ap.add_argument("--seed", type=int, default=6000)
    ap.add_argument("--train", default="dev", choices=["dev", "all"])
    ap.add_argument("--exclude", default="", help="tasks the parent does not show (a held-out split)")
    a = ap.parse_args()
    import metaworld.env_dict as ED
    from dev_eval_mw import DEV_TEST
    from step1.external import mw_mind as MM
    from step1.external.mw_pool import MWPool
    from step1.external.mw_see import SeenMap, GoalPlaces
    out = set(a.exclude.split(",")) - {""}
    tasks = [t for t in ED.ML45_V3["train"] if (a.train == "all" or t not in DEV_TEST) and t not in out]
    places, rng, t0 = GoalPlaces(), np.random.default_rng(a.seed), time.time()
    for j, task in enumerate(tasks):
        for gi in range(a.goals):
            seed = a.seed + 100 * j + gi
            pool = MWPool(1, task, seed=seed, goal_hidden=True); pool.reset([seed]); pool.hold_task()
            pool.reset([seed]); u = pool.envs[0].unwrapped
            P = [MM._pos(u, k) for k in range(pool.layout.n_obj)]
            start = np.asarray(getattr(u, "obj_init_pos", P[0] if P else u.tcp_center), float)[:3]
            seen = SeenMap.look(pool, 0, things=P)
            places.teach(seen, np.asarray(u._target_pos, float), start, rng)    # "there", the parent points
            pool.close()
    pickle.dump(places, open(a.out, "wb"))
    print(f"shown {places.n_goals} goals in {len(tasks)} tasks, {len(places.gut.v)} places felt "
          f"({time.time() - t0:.0f} s); saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
