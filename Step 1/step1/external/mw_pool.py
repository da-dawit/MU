"""E Meta-World environments of one task, in this process (MuJoCo is fast), with the interface MU's CausalWorld scripts
use (cw_client.CWPool), so the same mind runs on either robot (ADR-E58). MU is Dawit Chun's idea.

  pool = MWPool(E, "pick-place-v3", goal_hidden=False)
  O, S = pool.reset(seeds)                         # O (E, 39) Meta-World's state; S the robot's own senses
  O, R, done, info, S = pool.step(A, sense=True)   # A (E, 4): the hand's move and the gripper (mw_objects.act)
  O, R, done, info, S = pool.step_one(i, a)        # one world alone (a mind acting in world i)
  pool.body                                        # where the arm is rooted (proprioception): what "toward me" means
  pool.hold_task()                                 # later resets keep each world's task (the meta-test protocol)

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
BASE = "right_arm_base_link"                # where the arm is rooted: "toward me" (proprioception)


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
        self.body = (np.asarray(u.data.xpos[m.body(BASE).id]).copy() if self._has(m, BASE) else np.zeros(3))  # felt
        self.layout = None
        self.recorder = None                       # mw_record.Record: when set, every step is written down
        self._last = {}                            # per world: (O, S) after its latest step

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

    def sense_one(self, i):
        """The robot's own senses in world i (see the module's docstring), as arrays without the world axis."""
        n = max(self.layout.n_obj, 1)
        out = dict(tips=np.zeros((3, 3)), tip_force=np.zeros(3, np.float32), tip_force_cube=np.zeros(3, np.float32),
                   touch_obj=np.zeros((3, n), np.float32), touch_pos=np.zeros((3, n, 3)))
        f6 = np.zeros(6); u = self.envs[i].unwrapped; m, d = u.model, u.data
        out["tips"][0] = d.xpos[self.pad_body[0]]; out["tips"][1] = d.xpos[self.pad_body[1]]; out["tips"][2] = u.get_endeff_pos()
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
                out["tip_force"][pad] += fn
                for k, group in enumerate(self.objs[i]):
                    if other in group:
                        out["tip_force_cube"][pad] += fn; out["touch_obj"][pad, k] += fn
                        out["touch_pos"][pad, k] += fn * np.asarray(con.pos)
        w = out["touch_obj"][..., None]
        out["touch_pos"] = np.where(w > 0, out["touch_pos"] / np.maximum(w, 1e-12), 0.0)
        return out

    def _sense(self):
        one = [self.sense_one(i) for i in range(self.n)]
        return {k: np.stack([o[k] for o in one]) for k in one[0]}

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
        S = self._sense()
        self._last = {i: (O[i:i + 1].copy(), {k: v[i:i + 1] for k, v in S.items()}) for i in range(self.n)}
        return O, S

    def step(self, A, sense=False):
        out = [e.step(np.asarray(a, np.float32)) for e, a in zip(self.envs, np.asarray(A))]
        O = self._hide(np.stack([np.asarray(o[0], np.float64) for o in out]))
        if self.recorder is not None or sense:
            S_ = self._sense()
            for i in range(self.n):
                Si = {k: v[i:i + 1] for k, v in S_.items()}
                if self.recorder is not None and i in self._last:
                    self.recorder.add(self, *self._last[i], np.asarray(A)[i], O[i:i + 1], Si)
                self._last[i] = (O[i:i + 1].copy(), Si)
        R = np.array([o[1] for o in out], np.float32)
        done = np.array([bool(o[2] or o[3]) for o in out])
        info = [dict(o[4]) for o in out]
        for d_ in info:                                     # CausalWorld's name for success, for MU's scripts
            d_["fractional_success"] = float(d_.get("success", 0.0))
        return (O, R, done, info, S_) if sense else (O, R, done, info)

    def step_one(self, i, a):
        """One step of world i alone: (O (1, 39), R, done, info, S), with the world axis kept."""
        o, r, term, trunc, info = self.envs[i].step(np.asarray(a, np.float32))
        O = self._hide(np.asarray(o, np.float64)[None].copy())
        info = dict(info); info["fractional_success"] = float(info.get("success", 0.0))
        S = {k: v[None] for k, v in self.sense_one(i).items()}
        if self.recorder is not None and i in self._last:
            self.recorder.add(self, *self._last[i], a, O, S)
        self._last[i] = (O.copy(), S)
        return O, float(r), bool(term or trunc), info, S

    def hold_task(self, hold=True):
        """Keep each world's task (its objects' places and its goal) through later resets, as the meta-test protocol
        does (Meta-World's toggle_sample_tasks_on_reset(False)); without it, every reset draws a new task."""
        for e in self.envs:
            w = e
            while w is not None and not hasattr(w, "sample_tasks_on_reset"):
                w = getattr(w, "env", None)
            if w is not None:
                w.sample_tasks_on_reset = not hold

    def describe(self):
        return self.layout

    def close(self):
        for e in self.envs:
            e.close()
