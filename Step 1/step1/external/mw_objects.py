"""MU's view of a Meta-World scene (ADR-E58): the Sawyer as `cw_objects` is the TriFinger. MU is Dawit Chun's idea.

  pool = MWPool(E, "pick-place-v3"); O, S = pool.reset(seeds)      # S: the robot's own senses (pads, touch)
  felt = FeltExtent(pool.n_obj); ob = objects(O, S, felt)
  ob["movable"] (E, N, 16)   size, position, orientation (x, y, z, w), velocity, spin: CausalWorld's layout
  ob["goal"] (E, 1, 10)      size, position, orientation (zeroed when the goal is hidden, as in ML45)
  ob["tips"] (E, 3, 3)       the right pad, the left pad, the hand
  A = act(targets, ob)       MU's fingertip targets (E, 9) -> the Sawyer's action (E, 4)

What Meta-World gives MU, as it gives every method: its 39-number state (Meta-World+ App. A.4).
- The hand's position, and the gripper's opening (0 closed, 1 open).
- Each of up to two objects' position and orientation.
- The same 18 numbers from the previous step.
- The goal, zeroed when it is hidden.
It gives no sizes, no velocities and no touch. MU fills them in the way a body would:
- **Velocities and spins** come from the two frames the state already stacks.
- **Sizes are felt** (`FeltExtent`): where the pads stop when they close on a thing, in that thing's own frame, the way
  a hand learns a shape by holding it. Until something is touched, a prior.
- **Touch** is the robot's own: the contact force on each pad (`MWPool`'s senses), as CausalWorld's `step_sense`.
- **The pads' positions** are the robot's own proprioception. `check_mw.py` measures how well the 39 numbers alone
  predict them (hand and opening).
"""
from __future__ import annotations

import numpy as np

HAND, GRIP = slice(0, 3), 3                        # Meta-World's 39-number state
OBJ = ((slice(4, 7), slice(7, 11)), (slice(11, 14), slice(14, 18)))   # each object's position, orientation (x, y, z, w)
PREV = 18                                          # the previous step's 18 numbers follow the present's
GOAL = slice(36, 39)
DT = 0.0125                                        # s per step (frame_skip 5 x 2.5 ms)
ACTION_SCALE = 0.01                                # m of hand target per unit of action
PAD_HALF = 0.003                                   # half the pads' thickness (m)
PRIOR_HALF = 0.02                                  # an untouched thing's half-extent (m): a hand-sized guess


def _qmul(a, b):
    """Quaternion product, (x, y, z, w) order, numpy (..., 4)."""
    ax, ay, az, aw = np.moveaxis(a, -1, 0); bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def _rotate_inv(q, v):
    """v (..., 3) into the frame of orientation q (..., 4), (x, y, z, w)."""
    qc = q * np.array([-1, -1, -1, 1.0]); p = np.concatenate([v, np.zeros_like(v[..., :1])], -1)
    return _qmul(_qmul(qc, p), q)[..., :3]


def _spin(q0, q1):
    """The rotation vector per second that takes orientation q0 to q1 in one step (world frame)."""
    dq = _qmul(q1, q0 * np.array([-1, -1, -1, 1.0]))
    dq = dq * np.where(dq[..., 3:4] < 0, -1.0, 1.0)
    s = np.linalg.norm(dq[..., :3], axis=-1, keepdims=True)
    ang = 2 * np.arctan2(s, dq[..., 3:4])
    return np.where(s > 1e-9, dq[..., :3] / np.maximum(s, 1e-9) * ang, 0.0) / DT


def present(O):
    """Which of the two object slots a task fills (E, 2) bool: an empty slot is all zeros, in both frames."""
    O = np.asarray(O)
    return np.stack([np.abs(O[:, np.r_[p, q, p.start + PREV:p.stop + PREV, q.start + PREV:q.stop + PREV]]).sum(1) > 0
                     for p, q in OBJ], 1)


class FeltExtent:
    """Each object's half-extents in its own frame, felt by the pads. Where a pad touches object k (the contact point
    it feels) marks how far the surface lies from the object's centre along that direction. Per axis, it keeps the
    largest felt distance so far; untouched axes keep the prior. One per pool (its worlds share a task)."""

    def __init__(self, n_obj, prior=PRIOR_HALF):
        self.half = np.full((n_obj, 3), prior, np.float64); self.touched = np.zeros((n_obj, 3), bool)
        self.n_touch = 0

    def feel(self, O, S):
        """Update from a step: O (E, 39) the state; S the senses (touch_obj (E, 3, n_obj), the force per pad and object
        in N; touch_pos (E, 3, n_obj, 3), where it presses)."""
        O = np.asarray(O)
        for k in range(self.half.shape[0]):
            pos, q = O[:, OBJ[k][0]], O[:, OBJ[k][1]]
            for pad in (0, 1):
                on = S["touch_obj"][:, pad, k] > 0.2
                if not on.any():
                    continue
                loc = np.abs(_rotate_inv(q[on], S["touch_pos"][on, pad, k] - pos[on]))
                ax = loc.argmax(-1)                               # the face it pressed: its farthest axis
                for i, a in enumerate(ax):
                    d = float(np.clip(loc[i, a], 0.003, 0.2))
                    self.half[k, a] = d if not self.touched[k, a] else max(self.half[k, a], d)
                    self.touched[k, a] = True
                self.n_touch += int(on.sum())

    def size(self, k):
        return 2 * self.half[k]


def objects(O, S=None, felt: FeltExtent | None = None, n_obj=None):
    """MU's object view of Meta-World states O (E, 39) (see the module's docstring). S: the robot's senses from
    MWPool (the pads' positions); without them the pads are placed from the hand and the opening."""
    O = np.asarray(O, np.float64); E = len(O)
    n_obj = int(present(O).any(0).sum()) if n_obj is None else n_obj
    mov = np.zeros((E, n_obj, 16))
    for k in range(n_obj):
        p, q = OBJ[k]
        pos, quat = O[:, p], O[:, q]; pos0, quat0 = O[:, p.start + PREV:p.stop + PREV], O[:, q.start + PREV:q.stop + PREV]
        quat = quat / np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-9)
        quat0 = np.where(np.linalg.norm(quat0, axis=-1, keepdims=True) > 0.5,
                         quat0 / np.maximum(np.linalg.norm(quat0, axis=-1, keepdims=True), 1e-9), quat)
        mov[:, k, 0:3] = felt.size(k) if felt is not None else 2 * PRIOR_HALF
        mov[:, k, 3:6] = pos; mov[:, k, 6:10] = quat
        mov[:, k, 10:13] = (pos - pos0) / DT; mov[:, k, 13:16] = _spin(quat0, quat)
    goal = np.zeros((E, 1, 10)); goal[:, 0, 3:6] = O[:, GOAL]; goal[:, 0, 9] = 1.0
    goal[:, 0, 0:3] = mov[:, 0, 0:3] if n_obj else 2 * PRIOR_HALF          # a goal the size of what it is for
    if S is not None and "tips" in S:
        tips = np.asarray(S["tips"], np.float64)
    else:                                                  # placed from the hand and the opening (no proprioception)
        h = O[:, HAND]; off = np.zeros((E, 3)); off[:, 1] = 0.047 * O[:, GRIP]
        tips = np.stack([h - off, h + off, h], 1)
    return dict(movable=mov, fixed=np.zeros((E, 0, 10)), goal=goal, tips=tips, grip=O[:, GRIP].copy(),
                goal_known=np.abs(O[:, GOAL]).sum(1) > 0, movable_names=[f"obj{k + 1}" for k in range(n_obj)],
                fixed_names=[], goal_names=["goal"])


def act(targets, ob, hold_closed=None, gap=0.002):
    """The Sawyer's body schema: MU's fingertip targets (E, 9) for the right pad, the left pad and the hand, as the
    Sawyer can carry them out (E, 4). The hand moves by the pads' mean displacement (its own target is not a contact:
    the pads move rigidly with it). The gripper closes while the pads' targets are nearer each other than the pads
    are, opens while they are farther apart, and otherwise keeps what it did (hold_closed (E,) bool)."""
    t = np.asarray(targets, np.float64).reshape(-1, 3, 3); tips = np.asarray(ob["tips"], np.float64)
    d = ((t[:, 0] - tips[:, 0]) + (t[:, 1] - tips[:, 1])) / 2
    A = np.zeros((len(t), 4), np.float32)
    A[:, 0:3] = np.clip(d / ACTION_SCALE, -1.0, 1.0)
    want, now = np.linalg.norm(t[:, 1] - t[:, 0], axis=-1), np.linalg.norm(tips[:, 1] - tips[:, 0], axis=-1)
    grip = np.where(want < now - gap, 1.0, np.where(want > now + gap, -1.0, np.nan))
    keep = np.ones(len(t), bool) if hold_closed is None else np.asarray(hold_closed, bool)
    A[:, 3] = np.where(np.isnan(grip), np.where(keep, 1.0, -1.0), grip)
    return A
