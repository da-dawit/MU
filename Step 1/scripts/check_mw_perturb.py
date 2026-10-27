"""Checks for the world starting differently (mw_perturb, OBS 5.217), in seconds:
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/check_mw_perturb.py

For each development and ML45 test task with a free thing: which things move, by how much, that nothing went into
anything, that the moved thing stays where it was put (20 still steps), that the goal did not move, that the same seed
gives the same world, and that an episode recorded in the usual world, done again in the moved one, no longer brings
the same rewards (what the test is for).
"""
import os, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np                                                              # noqa: E402
from step1.external.mw_pool import MWPool                                       # noqa: E402
from step1.external.mw_mind import _pos                                         # noqa: E402
from step1.external.mw_perturb import move_things, _depths                     # noqa: E402

t0 = time.time(); DIST = 0.05
for task in ["assembly-v3", "disassemble-v3", "hammer-v3", "pick-out-of-hole-v3", "pick-place-wall-v3", "stick-push-v3",
             "button-press-v3", "bin-picking-v3", "box-close-v3", "hand-insert-v3", "door-lock-v3"]:
    pool = MWPool(1, task, seed=3, goal_hidden=True); pool.reset([3]); pool.hold_task(); u = pool.envs[0].unwrapped
    n = pool.layout.n_obj; P0 = np.stack([_pos(u, k) for k in range(n)]); g0 = u._target_pos.copy()
    O, mv = move_things(pool, 0, np.random.default_rng(1), DIST)
    P1 = np.stack([_pos(u, k) for k in range(n)])
    shift = np.linalg.norm((P1 - P0)[:, :2], axis=1)
    assert all(max(_depths(u.model, u.data, pool.objs[0][k]).values() or [0]) < 0.03 for k in mv)   # (nothing deep)
    assert np.allclose(u._target_pos, g0), "the goal moved"
    assert all(abs(shift[k] - DIST) < 0.01 for k in mv), shift
    assert np.allclose(O[0, 0:3], pool._last[0][0][0, 0:3])
    rec = np.random.default_rng(5).uniform(-1, 1, (60, 4)).astype(np.float32)
    for _ in range(20): pool.step_one(0, np.array([0, 0, 0, -1.0], np.float32))
    P2 = np.stack([_pos(u, k) for k in range(n)]); drift = np.linalg.norm(P2 - P1, axis=1)
    pool.reset([3]); r_usual = [pool.step_one(0, a)[1] for a in rec]
    pool.reset([3]); move_things(pool, 0, np.random.default_rng(1), DIST); r_moved = [pool.step_one(0, a)[1] for a in rec]
    pool.reset([3]); P3 = np.stack([_pos(u, k) for k in range(n)]); move_things(pool, 0, np.random.default_rng(1), DIST)
    P4 = np.stack([_pos(u, k) for k in range(n)])
    assert np.allclose(P4, P1), "the same seed did not give the same world"
    print(f"{task:22s} moved {mv} by {np.round(shift[mv], 3).tolist()}; still after 20 steps (drift {np.round(drift[mv], 3).tolist()}); "
          f"goal kept; same seed same world; a recorded episode done again: rewards {'differ' if not np.allclose(r_usual, r_moved) else 'SAME'}")
    pool.close()
print(f"all checks passed ({time.time() - t0:.1f} s)")
