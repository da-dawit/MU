"""Object-centric perception for any CausalWorld task (ADR-E54, item 1): the task's own observation keys say which objects
there are, which move, which are fixed, and which are goals. No per-task slices, no adapters.

CausalWorld builds the structured observation as the robot's keys, then the task stage's keys, each value flattened
(task_generators/base_task.py, filter_structured_observations). A stage key is "<object>_<field>": type (1), size (3),
cartesian_position (3), orientation (4, a quaternion), linear_velocity (3), angular_velocity (3). Movable blocks have
all six; fixed objects (a wall) and goals (silhouettes, named "goal...") have no velocities.

  lay = layout(robot_keys, stage_keys)      # from the server's "describe" (cw_server.py)
  objs = objects(O, lay)                    # dict of arrays: movable (E, N, 16), fixed (E, M, 10), goals (E, G, 10), tips
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FIELDS = {"type": 1, "size": 3, "cartesian_position": 3, "orientation": 4, "linear_velocity": 3, "angular_velocity": 3}
ROBOT = {"time_left_for_task": 1, "joint_positions": 9, "joint_velocities": 9, "end_effector_positions": 9,
         "joint_torques": 9, "action_joint_positions": 9}
MOVING = ("size", "cartesian_position", "orientation", "linear_velocity", "angular_velocity")   # 16 numbers
STILL = ("size", "cartesian_position", "orientation")                                           # 10 numbers


@dataclass
class Layout:
    robot: dict = field(default_factory=dict)        # robot key -> slice
    objects: dict = field(default_factory=dict)      # object name -> {field: slice}
    size: int = 0

    def kind(self, name):
        """'goal', 'movable' (it has velocities) or 'fixed'."""
        if name.startswith("goal"):
            return "goal"
        return "movable" if "linear_velocity" in self.objects[name] else "fixed"

    def names(self, kind):
        return [n for n in self.objects if self.kind(n) == kind]


def layout(robot_keys, stage_keys):
    """The flat observation's slices, from the task's own key lists (robot first, then stage, in order)."""
    lay, o = Layout(), 0
    for k in robot_keys:
        n = ROBOT[k]; lay.robot[k] = slice(o, o + n); o += n
    for k in stage_keys:
        f = next((f_ for f_ in sorted(FIELDS, key=len, reverse=True) if k.endswith("_" + f_)), None)
        if f is None:
            raise ValueError(f"unknown stage key {k}")
        name = k[: -len(f) - 1]
        lay.objects.setdefault(name, {})[f] = slice(o, o + FIELDS[f]); o += FIELDS[f]
    lay.size = o
    return lay


def objects(O, lay):
    """Per-object arrays from flat observations O (E, size): movable (E, N, 16), fixed (E, M, 10), goals (E, G, 10),
    each object's fields in MOVING / STILL order, and the fingertips (E, 3, 3); names keep the task's order."""
    O = np.asarray(O, np.float32)
    if O.shape[1] != lay.size:
        raise ValueError(f"observation of {O.shape[1]} numbers, layout of {lay.size}")
    out = {"tips": O[:, lay.robot["end_effector_positions"]].reshape(-1, 3, 3)}
    for kind, fields in (("movable", MOVING), ("fixed", STILL), ("goal", STILL)):
        names = lay.names(kind)
        out[kind + "_names"] = names
        out[kind] = (np.stack([np.concatenate([O[:, lay.objects[n][f]] for f in fields], 1) for n in names], 1)
                     if names else np.zeros((len(O), 0, sum(FIELDS[f] for f in fields)), np.float32))
    return out
