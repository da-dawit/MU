"""Every step of chosen goals of the meta-test, kept for analysis (OBS 5.213): why MU never met success in some goals
(assembly, pick-place-wall, stick-push: is the goal not found, or found and not done?).
  MU_... PYTHONPATH=. python scripts/trace_mw_goals.py --mind M.pkl --models DIR --goals assembly-v3:3,7 ... --out DIR

For each goal (task:seed), as dev_eval_mw.meta_test runs it (10 adaptation episodes with the reward, then 3 without),
writes <out>/<task>_g<seed>.npz: per step the episode, the hand, every thing's place, the reward and Meta-World's
success; per try (MWMind.trace) the verb, how it went, where it aimed, where the thing went, the best reward; the goal's
true place; and what MU believed at the end.
"""
import argparse, json, multiprocessing as mp, os, sys, time, warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
import numpy as np                                                                     # noqa: E402
import dev_eval_mw as DE                                                               # noqa: E402


def trace(job):
    task, seed, out = job
    from step1.external import mw_mind as MM
    from step1.external.mw_feel import Feel
    from step1.external.mw_pool import MWPool
    t0 = time.time(); m = DE.mind_for_test("progress"); m.trace = []
    pool = MWPool(1, task, seed=seed, goal_hidden=True); pool.reset([seed]); pool.hold_task(); u = pool.envs[0].unwrapped
    rows, tries, ep = [], [], [0]
    step = pool.step_one

    def rec(i, a):
        o = step(i, a)
        P = [MM._pos(u, j) for j in range(pool.layout.n_obj)]
        rows.append(np.concatenate([[ep[0]], o[0][0, 0:3], np.ravel(P), [o[1], o[3]["success"]], np.asarray(a, float)]))
        return o
    pool.step_one = rec
    feel = None; res = []
    for e in range(13):
        ep[0] = e; O, _ = pool.reset([seed]); feel = feel or Feel(pool.layout.n_obj); n0 = len(m.trace)
        o = m.live(pool, 0, feel, O[0], felt_reward=e < 10)
        res.append(bool(o["success"])); tries += [dict(t_, episode=e) for t_ in m.trace[n0:]]
    g = feel.guess(); target = np.asarray(u._target_pos, float).copy()
    del pool.step_one; pool.close()
    np.savez_compressed(os.path.join(out, f"{task}_g{seed}.npz"), steps=np.array(rows), target=target,
                        n_obj=pool.layout.n_obj, success=np.array(res),
                        tries=json.dumps(tries, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)),
                        belief=json.dumps([str(g[0]), np.asarray(g[1]).tolist()] if g else None))
    return task, seed, res, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mind", required=True); ap.add_argument("--models", default=None)
    ap.add_argument("--goals", nargs="+", required=True, help="task:seed,seed,...")
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    jobs = [(g.split(":")[0], int(s), a.out) for g in a.goals for s in g.split(":")[1].split(",")]
    with mp.get_context("spawn").Pool(a.workers, initializer=DE._init, initargs=(a.mind, a.models)) as pool:
        for task, seed, res, dt in pool.imap_unordered(trace, jobs):
            print(f"{task} goal {seed}: adaptation met success in {sum(res[:10])} of 10; evaluation {sum(res[10:])} of 3 "
                  f"({dt:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
