"""E Meta-World environments of one task, in this process (MuJoCo is fast), with the interface MU's CausalWorld scripts
use (cw_client.CWPool), so the same mind runs on either robot (ADR-E58). MU is Dawit Chun's idea.

  pool = MWPool(E, "pick-place-v3", goal_hidden=False)
  O, S = pool.reset(seeds)                         # O (E, 39) Meta-World's state; S the robot's own senses
  O, R, done, info, S = pool.step(A, sense=True)   # A (E, 4): the hand's move and the gripper (mw_objects.act)

The robot's own senses S (as CausalWorld's `step_sense`):
- tips (E, 3, 3): the right pad, the left pad and the hand (proprioception);
- tip_force (E, 3): each pad's total contact normal force (N);
- tip_force_cube (E, 3): the part from the task's objects;
- touch_obj (E, 3, n_obj): that part, object by object;
- touch_pos (E, 3, n_obj, 3): where on each object each pad touches it (the force-weighted contact point), as a
  fingertip feels where it presses.
There are no joint torques (the Sawyer is moved through its mocap), so the body's effort is read from its commands.

`goal_hidden`: the goal is zeroed in the observation, as the ML benchmarks do (Meta-World+). Only the observation
changes, never the reward or success. Meta-World resets its own flag whenever it sets a task, so the pool zeroes the goal
itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PADS = ("rightpad", "leftpad")
FINGERS = (("rightclaw", "rightpad"), ("leftclaw", "leftpad"))   # a finger touches with its claw or its pad
ROBOT_ROOT = "right_hand"                   # the hand's subtree: hand, claws, pads


@dataclass
class MWLayout:
    task: str
    n_obj: int
    goal_hidden: bool
    obj_bodies: list = field(default_factory=list)      # per object slot: the bodies that are that object


class MWPool:
    def __init__(self, n, task, seed=0, goal_hidden=False):
        import gymnasium as gym
        import metaworld                                                     # noqa: F401  (registers the tasks)
        import mujoco
        self.mj = mujoco
        self.task, self.n, self.goal_hidden = task, n, goal_hidden
        self.envs = [gym.make("Meta-World/MT1", env_name=task, seed=seed + i) for i in range(n)]
        u = self.envs[0].unwrapped; m = u.model
        self.pad_body = [m.body(p).id for p in PADS]
        self.finger_bodies = [{m.body(b).id for b in f} for f in FINGERS]
        self.robot = self._subtree(m, m.body(ROBOT_ROOT).id)
        self.static = {m.body("world").id} | ({m.body("tablelink").id} if self._has(m, "tablelink") else set())
        self.layout = None

    @staticmethod
    def _has(m, name):
        try:
            m.body(name); return True
        except KeyError:
            return False

    @staticmethod
    def _subtree(m, root):
        out = {root}
        for b in range(m.nbody):
            p = b
            while p > 0:
                if p in out:
                    out.add(b); break
                p = m.body_parentid[p]
        return out

    def __len__(self):
        return self.n

    def _objects_of(self, u):
        """Per object slot, the bodies that make that object: of the bodies that can move (they or an ancestor have a
        joint, the robot excepted), the one with a part nearest the object's reported position, and the whole moving part
        it belongs to (a drawer with its handle, a door with its knob)."""
        m, d = u.model, u.data
        pos = np.asarray(u._get_pos_objects()); slots = len(pos) // 3

        def jointed_root(b):
            r = b
            while r > 0 and m.body_jntnum[r] == 0:
                r = m.body_parentid[r]
            return r if r > 0 and m.body_jntnum[r] > 0 else None
        movable = [b for b in range(1, m.nbody) if b not in self.robot and jointed_root(b) is not None
                   and jointed_root(b) not in self.robot]
        geoms = {b: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b] for b in movable}

        def dist(b, p):
            pts = [d.geom_xpos[g] for g in geoms[b]] or [d.xpos[b]]
            return min(np.linalg.norm(q - p) for q in pts)
        out = []
        for k in range(slots):
            p = pos[3 * k:3 * k + 3]
            if not movable:
                out.append(set()); continue
            near = min(movable, key=lambda b: dist(b, p))
            out.append(self._subtree(m, jointed_root(near)) - self.robot)
        return out

    def _sense(self):
        S = dict(tips=np.zeros((self.n, 3, 3)), tip_force=np.zeros((self.n, 3), np.float32),
                 tip_force_cube=np.zeros((self.n, 3), np.float32),
                 touch_obj=np.zeros((self.n, 3, max(self.layout.n_obj, 1)), np.float32),
                 touch_pos=np.zeros((self.n, 3, max(self.layout.n_obj, 1), 3)))
        f6 = np.zeros(6)
        for i, e in enumerate(self.envs):
            u = e.unwrapped; m, d = u.model, u.data
            S["tips"][i, 0] = d.xpos[self.pad_body[0]]; S["tips"][i, 1] = d.xpos[self.pad_body[1]]
            S["tips"][i, 2] = u.get_endeff_pos()
            for c in range(d.ncon):
                con = d.contact[c]
                b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
                for pad, fb in enumerate(self.finger_bodies):
                    if b1 not in fb and b2 not in fb:
                        continue
                    other = b2 if b1 in fb else b1
                    if other in self.robot:
                        continue
                    self.mj.mj_contactForce(m, d, c, f6); fn = abs(float(f6[0]))
                    S["tip_force"][i, pad] += fn
                    for k, group in enumerate(self.objs[i]):
                        if other in group:
                            S["tip_force_cube"][i, pad] += fn; S["touch_obj"][i, pad, k] += fn
                            S["touch_pos"][i, pad, k] += fn * np.asarray(con.pos)
        w = S["touch_obj"][..., None]
        S["touch_pos"] = np.where(w > 0, S["touch_pos"] / np.maximum(w, 1e-12), 0.0)
        return S

    def _hide(self, O):
        if self.goal_hidden:
            O[:, 36:39] = 0.0
        return O

    def reset(self, seeds=None):
        seeds = list(range(self.n)) if seeds is None else list(seeds)
        O = self._hide(np.stack([np.asarray(e.reset(seed=int(s))[0], np.float64) for e, s in zip(self.envs, seeds)]))
        if self.layout is None:
            from step1.external.mw_objects import present
            self.layout = MWLayout(self.task, int(present(O).any(0).sum()), self.goal_hidden)
        self.objs = [self._objects_of(e.unwrapped) for e in self.envs]
        self.layout.obj_bodies = [sorted(int(b) for b in g) for g in self.objs[0]]
        return O, self._sense()

    def step(self, A, sense=False):
        out = [e.step(np.asarray(a, np.float32)) for e, a in zip(self.envs, np.asarray(A))]
        O = self._hide(np.stack([np.asarray(o[0], np.float64) for o in out]))
        R = np.array([o[1] for o in out], np.float32)
        done = np.array([bool(o[2] or o[3]) for o in out])
        info = [dict(o[4]) for o in out]
        for d_ in info:                                     # CausalWorld's name for success, for MU's scripts
            d_["fractional_success"] = float(d_.get("success", 0.0))
        return (O, R, done, info, self._sense()) if sense else (O, R, done, info)

    def describe(self):
        return self.layout

    def close(self):
        for e in self.envs:
            e.close()
