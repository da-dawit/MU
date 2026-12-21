"""The felt judge (ADR-E87; OBS 5.282-5.284): which ways of holding a block work here, known from MU's own tries.

A grip's outcome is chaotic in its details (OBS 5.282: a 0.1% change of squeeze moves pick-and-place's success by
0.13), so no imagination can pick between near-identical grips; but the kind of grip matters, and people know it by
feel, from experience. In deliberate practice (scripts/probe_cw_choice.py --scene), MU tries its own candidates in
copies of training worlds and feels what each achieved (its last fractional success). The judge keeps those tries,
each a point in a felt space of the grip relative to the scene, and values a new candidate by the tries nearest it
(k nearest neighbours in the standardized space, per task): procedural knowledge, not simulation. Frozen at test.

features() is the one definition of the felt space: scripts/analyze_choice_judge.py (feasibility) and Thinker.think
(MU_JUDGE) both use it.
"""
from __future__ import annotations

import json, math

import numpy as np

NAMES = ["along", "third_side", "third", "pair01", "pair02", "pair12", "swing", "turn_deg", "way", "rise", "h", "depth_cm",
         "rate_mm", "lat", "valence", "practised"]


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _yaw(q):
    q = np.asarray(q, float); q = q / max(np.linalg.norm(q), 1e-8)
    return math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))


def features(movable, home, cand, sub):
    """A candidate grip's place in the felt space. movable (N, 16) the world's movable objects, home (3, 3) the
    fingers' homes, cand the candidate (face, lat, hfrac, use, depth, rate, valence, source), sub its subgoal (block,
    goal, yaw, sym). Relative to the scene: the grip's axis against the way to the goal, the third finger's side,
    which fingers grip and how far they swing round to their faces, the turn the goal asks for, the way's length and
    rise; and the grip itself: height, squeeze, pace, place along the face, its felt valence, practised or not."""
    mov = np.asarray(movable, float); b = mov[int(sub["block"])]; home = np.asarray(home, float)
    goal = np.asarray(sub["goal"], float)
    yb = _yaw(b[6:10]); way = goal[0:2] - b[3:5]; th = math.atan2(way[1], way[0]); dist = float(np.linalg.norm(way))
    face = np.asarray(cand["face"]); use = np.asarray(cand["use"], bool)
    core = [i for i in range(3) if face[i] >= 0 and any(face[j] >= 0 and (face[i] - face[j]) % 4 == 2 for j in range(3) if j != i)]
    ax = yb + face[core[0]] * math.pi / 2 if core else yb
    along = math.cos(ax - th) ** 2
    third = [i for i in range(3) if face[i] >= 0 and i not in core]
    side = math.cos(yb + face[third[0]] * math.pi / 2 - th) if third else 0.0
    pair = tuple(sorted(core)[:2]) if len(core) >= 2 else (0, 0)
    pid = {(0, 1): 0, (0, 2): 1, (1, 2): 2}.get(pair, 3)
    swing = sum(abs(_wrap(yb + face[i] * math.pi / 2 - math.atan2(home[i, 1] - b[4], home[i, 0] - b[3])))
                for i in range(3) if face[i] >= 0)
    sym = float(sub.get("sym", math.pi / 2)) or math.pi / 2
    turn = abs((float(sub.get("yaw", 0.0)) - yb + sym / 2) % sym - sym / 2)
    lat = np.asarray(cand["lat"], float); h = float(np.mean(np.asarray(cand["hfrac"], float)))
    return [along, side, float(len(third) > 0), float(pid == 0), float(pid == 1), float(pid == 2), swing,
            math.degrees(turn), dist, float(goal[2] - b[5]), h, float(cand["depth"]) * 100, float(cand["rate"]) * 1000,
            float(np.mean(np.abs(lat[use]))) if use.any() else 0.0, float(cand.get("valence", 0.0)),
            float(str(cand.get("source", "")).startswith("practice"))]


def tries_of(path, worlds=None):
    """A deliberate practice's tries (probe_cw_choice.py --scene's JSON): {task: (X (n, F), y (n,))}, from at most
    `worlds` worlds a task (the first ones)."""
    d = json.load(open(path)); out = {}
    for task, v in d["tasks"].items():
        W = [w for w in v["worlds"] if "scene" in w][:worlds]
        X, y = [], []
        for w in W:
            sc = w["scene"]
            for j, g in enumerate(w["grips"]):
                cand = dict(g, depth=w["depth"][j], rate=w["rate"][j], valence=w["valence"][j])
                X.append(features(sc["movable"], sc["home"], cand, g["subgoal"])); y.append(w["real"][j])
        if X:
            out[task] = (np.asarray(X, float), np.asarray(y, float))
    return out


class Judge:
    """Per task, the tries of deliberate practice; a candidate's value is the mean success of its k nearest tries in
    the standardized felt space (k = 25, or a twentieth of the tries if fewer than 500)."""

    def __init__(self, tries, k=25):
        self.k = k; self.data = {}
        for task, (X, y) in tries.items():
            mu, sd = X.mean(0), X.std(0) + 1e-6
            self.data[task] = ((X - mu) / sd, y, mu, sd)

    @classmethod
    def load(cls, path, worlds=None, k=25):
        return cls(tries_of(path, worlds), k=k)

    def knows(self, task):
        return task in self.data

    def value(self, task, X):
        """Values (n,) of candidates X (n, F) in task: the mean success of each one's nearest tries."""
        A, y, mu, sd = self.data[task]
        B = (np.atleast_2d(np.asarray(X, float)) - mu) / sd
        k = min(self.k, max(5, len(y) // 20))
        d = ((B[:, None, :] - A[None, :, :]) ** 2).sum(-1)
        return y[np.argsort(d, 1)[:, :k]].mean(1)
