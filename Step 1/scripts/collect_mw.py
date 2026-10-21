"""MU's experience on the Sawyer, written down for its world and hand models (ADR-E64): reward-free play, then
practice with the goal hidden, in one scene of each task, recorded step by step (mw_record) into one file per task,
the format cw_objworld's training scripts read (train_objworld5.py, train_hand5.py: mov, fix, tips, cmd, mov2, tips2).
  PYTHONPATH=. python scripts/collect_mw.py --tasks reach-v3,push-v3 --out results/mw_learn/data [--practice 10]
On the box, groups of tasks run as separate processes. The mind's memory and gut after each task are saved too, so the
evaluation starts from the mind that lived this life.
"""
from __future__ import annotations

import argparse, os, pickle, sys, time, warnings
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("MU_END", "sim")   # data for the world models from practice without touch: an open hand pressed
                                         # down on things, and what MU then did instead of pushing, taught them wrong
                                         # (imagined structure right on 8% of things with touch, 67% without; OBS 5.174)
from step1.external import mw_mind as MM                                         # noqa: E402
from step1.external.mw_record import Record                                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", default="results/mw_learn/data")
    ap.add_argument("--practice", type=int, default=10, help="practice episodes per task (0: play only)")
    ap.add_argument("--mind-out", default="mind.pkl", help="where this life's mind is saved (groups: one each)")
    ap.add_argument("--probe-repeats", type=int, default=10,
                    help="the practice scene's experiments recorded this many times more (OBS 5.173): the first run "
                         "re-ran them every episode, and its models learned imagination from those pushes")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    import step1.external.mu_story as MS; mind = MM.MWMind(MS.StoryMemory())
    for j, task in enumerate(a.tasks.split(",")):
        t0 = time.time(); rec = Record()
        mem, gut, n_play = MM.grow([task], seed=1000 + j, memory=mind.memory, gut=mind.gut, recorder=rec)
        mind.memory, mind.gut = mem, gut
        n_prac = MM.practice(mind, [task], seed=2000 + j, episodes=a.practice, recorder=rec) if a.practice else 0
        if a.probe_repeats:                                  # the experiment pushes, recorded as the first run did
            from step1.external.mw_pool import MWPool
            from step1.external.mw_probe import probe_world
            pool = MWPool(1, task, seed=2000 + j, goal_hidden=True); pool.recorder = rec
            pool.reset([2000 + j]); pool.hold_task()
            for _ in range(a.probe_repeats):
                pool.reset([2000 + j]); probe_world(pool, 0)
            pool.close()
        for n_obj, d in rec.arrays().items():
            np.savez_compressed(os.path.join(a.out, f"{task}__{n_obj}obj.npz"), **d)
        log(f"{task}: {len(rec)} transitions (play {n_play} steps, practice {n_prac}) in {time.time() - t0:.0f}s")
    with open(os.path.join(a.out, a.mind_out), "wb") as f:
        pickle.dump((mind.memory, mind.gut, getattr(mind, "felt_success", None)), f)


if __name__ == "__main__":
    main()
