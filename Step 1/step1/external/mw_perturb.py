"""The world starts differently: the things moved before an evaluation episode, the goal kept (OBS 5.217). MU is Dawit
Chun's idea.

  O, moved = move_things(pool, i, rng, dist)   # after pool.reset: each free thing slid `dist` along what it rests on

The meta-test holds each goal's task, so every episode of a goal starts exactly the same way, and doing again what
felt best (mw_repeat) brings a success back motion for motion. Understanding should not need that: a cause found by
insight ("the puck at that place") or a goal believed from feel holds wherever the puck starts. To tell memory from
understanding, each evaluation episode can start with the things moved:
- each free thing slides `dist` in a random direction along what it rests on (the table, its bin), turned as it was,
  at its height;
- the direction is drawn from the goal's and the episode's seed, so every arm meets the same changed world;
- a direction that would push the thing into something (a wall, a peg, its bin's side: a contact deeper than PEN beyond
  how deep it already was) is not taken; if none of TRIES is free, the thing stays;
- things on a path (a drawer, a door, a button) stay, and the goal does not move.
"""
from __future__ import annotations

import mujoco
import numpy as np

PEN = 0.003            # a contact this deep (m) means the moved thing went into something
TRIES = 16             # directions tried before a thing is left where it was


def _depths(m, d, bodies):
    """How deep the thing goes into each other body now (m): body -> deepest contact."""
    out = {}
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        other = b2 if b1 in bodies else b1 if b2 in bodies else None
        if other is not None and other not in bodies:
            out[other] = max(out.get(other, 0.0), -float(c.dist))
    return out


def _pierced(m, d, bodies, before=None):
    """Whether the thing went into something deeper than PEN beyond how deep it already was there (Meta-World's own
    reset leaves some things a few millimetres in the table; they rise in the first steps)."""
    before = before or {}
    return any(dep > max(before.get(b, 0.0), 0.0) + PEN for b, dep in _depths(m, d, bodies).items())


def move_things(pool, i, rng, dist):
    """Each free thing of world i slid `dist` (m) a random free way. Returns the observation now (the pool's last
    observation is updated too) and which things moved."""
    u = pool.envs[i].unwrapped; m, d = u.model, u.data
    moved = []
    for k, bodies in enumerate(pool.objs[i]):
        roots = [b for b in sorted(bodies) if m.body_jntnum[b] > 0
                 and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE]
        if not roots:
            continue                                         # (on a path: it stays)
        j = m.body_jntadr[roots[0]]; a = m.jnt_qposadr[j]; v = m.jnt_dofadr[j]
        q0 = d.qpos[a:a + 3].copy(); mujoco.mj_forward(m, d); before = _depths(m, d, bodies)
        for ang in rng.uniform(0.0, 2 * np.pi, TRIES):
            d.qpos[a:a + 2] = q0[:2] + dist * np.array([np.cos(ang), np.sin(ang)])
            d.qvel[v:v + 6] = 0.0
            mujoco.mj_forward(m, d)
            if not _pierced(m, d, bodies, before):
                moved.append(k)
                break
        else:
            d.qpos[a:a + 3] = q0; d.qvel[v:v + 6] = 0.0; mujoco.mj_forward(m, d)
    O = pool._hide(np.asarray(u._get_obs(), np.float64)[None].copy())
    pool._last[i] = (O.copy(), {key: x[None] for key, x in pool.sense_one(i).items()})
    return O, moved
