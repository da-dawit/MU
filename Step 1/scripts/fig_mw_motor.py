"""A GIF of motor skills learned in play (OBS 5.190-5.192): MU's first grasps of a thing, drawn at random from the wide
ranges it starts with, against the grasp its motor gut chooses after a life of play and practice.
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/fig_mw_motor.py [mind.pkl] [out_dir]

The task is reward-free: take the puck and carry it up and over to a place MU sees (a goal of its own, as in play).
Left: three babbled tries, as at the start of play. Right: the way its motor gut feels best for this thing after play
and practice (mw_motor.Motor.choose). The yellow cross marks where the try means to close the hand.
"""
from __future__ import annotations

import copy, os, pickle, sys, warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
import numpy as np                                                               # noqa: E402
import fig_mw_mind as FM                                                         # noqa: E402
from step1.external import mw_mind as MM, mw_objects as MO                       # noqa: E402
from step1.external.mw_grammar import Executor                                  # noqa: E402
from step1.external.mw_motor import Motor, frame, situation                      # noqa: E402
from step1.external.mw_pool import MWPool                                        # noqa: E402
from step1.external.mw_see import SeenMap                                        # noqa: E402
from step1.external.mu_probe import SceneGraph                                   # noqa: E402

MIND = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "box_mw", "mw_learned", "minds",
                                                           "L_s0.pkl")
FM.OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "..", "figures", "metaworld")
TASK, SEED, STEPS = "pick-place-v3", 7, 200


def try_once(theta, label, ok_label):
    pool = MWPool(1, TASK, seed=SEED); pool.reset([SEED]); u = pool.envs[0].unwrapped; cam = FM.Camera(u)
    p0 = MM._pos(u, 0); goal = p0 + np.array([0.08, -0.06, 0.12]); F = frame(p0, pool.body)
    ex = Executor([("grasp", "target"), ("carry_over", "target")], {"target": 0}, theta=theta, frame=F)
    close = p0 + np.asarray(theta["off"], float) @ F
    O, S = pool._last[0]; frames = []
    for t in range(STEPS):
        Og = O.copy(); Og[0, MO.GOAL] = goal
        A = ex.act(MO.objects(Og, S, n_obj=pool.layout.n_obj), S)
        O, R, d, info, S = pool.step_one(0, A[0])
        if t % 4 == 0 or ex.done[0] or ex.stuck[0]:
            img = FM.mark(cam(), FM.project(u, FM.CAM, close, FM.PANEL), (240, 200, 0))
            img = FM.mark(img, FM.project(u, FM.CAM, goal, FM.PANEL), (40, 200, 60))
            ev = ex.events[0][-1] if ex.events[0] else "reaching"
            frames.append((img, ev))
        if ex.done[0] or ex.stuck[0]:
            break
    got = float(np.linalg.norm(MM._pos(u, 0) - goal)) < 0.04
    pool.close()
    out = [FM.caption(img, f"{FM.short(TASK)}: {label}", ["take it up and over", ev.replace("_", " ")], None)
           for img, ev in frames]
    out[-1] = FM.caption(frames[-1][0], f"{FM.short(TASK)}: {label}", ["take it up and over",
                                                                        ok_label if got else "it did not get there"], got)
    return out + [out[-1]] * 8, got


def main():
    t = pickle.load(open(MIND, "rb")); motor = copy.deepcopy(t[3]["motor"])
    pool = MWPool(1, TASK, seed=SEED); pool.reset([SEED]); u = pool.envs[0].unwrapped
    P = np.stack([MM._pos(u, j) for j in range(pool.layout.n_obj)]); seen = SeenMap.look(pool, 0, things=P)
    g = SceneGraph(pool.layout.n_obj); g.rel[("free", 0)] = 1.0; g.rel[("liftable", 0)] = 1.0
    w = MM.way(np.array([0.0, 0.0, 1.0]), P[0], pool.body); pool.close()
    x = situation([float(g.has(q, 0)) for q in MM.KINDS], w, "carry_over", seen, 0, pool.body)
    rng = np.random.default_rng(3)
    left, n_ok = [], 0
    for j in range(3):                                            # babbled, as at the start of play
        fr, ok = try_once(Motor.sample("carry_over", rng), f"babbling, try {j + 1}", "there"); left += fr; n_ok += ok
    learned = motor.choose(x, "carry_over", np.random.default_rng(0))
    right, ok = try_once(learned, "after play: the gut's way", "there, the way it learned")
    print(f"babbled: {n_ok}/3 got there; learned: {'got there' if ok else 'did not'}; learned way {learned}", flush=True)
    FM.save(FM.grid([left, right], 2), "mu_motor_learned")


if __name__ == "__main__":
    main()
