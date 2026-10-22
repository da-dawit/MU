"""The parent shows the child where goals are, in the training scenes; the child keeps where each goal stood against what
it saw (mw_relate.Explanation, OBS 5.187):
  ~/.venvs/igen_mw/bin/python scripts/teach_relations_mw.py --mind <mind.pkl> --out <with_relations.pkl> [--goals 2]
          [--train dev|all]

For each training task (never a development-split or test task with --train dev) and a few of its goals, MU looks at the
scene before acting (mw_see) and the parent points to the goal; nothing is practised. The mind's other parts are kept.
"""
import argparse, os, pickle, sys, time, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                                                               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mind", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--goals", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--train", default="dev", choices=["dev", "all"])
    a = ap.parse_args()
    import metaworld.env_dict as ED
    from dev_eval_mw import DEV_TEST
    from step1.external import mw_mind as MM
    from step1.external.mw_pool import MWPool
    from step1.external.mw_see import SeenMap
    from step1.external.mw_relate import Scene, Explanation
    t = pickle.load(open(a.mind, "rb")); mem, gut, fs = t[:3]
    extra = t[3] if len(t) > 3 else {}
    extra = dict(extra) if isinstance(extra, dict) else {"done": extra}
    tasks = [x for x in ED.ML45_V3["train"] if a.train == "all" or x not in DEV_TEST]
    exs, t0 = [], time.time()
    for j, task in enumerate(tasks):
        for gi in range(a.goals):
            seed = a.seed + 100 * j + gi
            pool = MWPool(1, task, seed=seed, goal_hidden=True); pool.reset([seed]); pool.hold_task(); pool.reset([seed])
            u = pool.envs[0].unwrapped; P = [MM._pos(u, k) for k in range(pool.layout.n_obj)]
            if P:
                st = np.asarray(getattr(u, "obj_init_pos", P[0]), float)[:3]
                k = int(np.argmin([np.linalg.norm(p[:2] - st[:2]) for p in P]))   # the thing the goal is for
                sc = Scene.read(SeenMap.look(pool, 0, things=P), k, body=pool.body)
                exs.append(Explanation.of(sc, np.asarray(u._target_pos, float), source=task))   # "there"
            pool.close()
    extra["explanations"] = exs
    pickle.dump((mem, gut, fs, extra), open(a.out, "wb"))
    print(f"shown {len(exs)} goals in {len(tasks)} tasks ({sum(e.kind != 'start' for e in exs)} against a structure; "
          f"{time.time() - t0:.0f} s); saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
