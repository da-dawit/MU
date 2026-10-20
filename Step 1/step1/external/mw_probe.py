"""Thought experiments on the Sawyer, in a copy of the scene (math/19 §2.2; ADR-E59). MU is Dawit Chun's idea.

  g = probe_world(pool, i)        # world i of an MWPool: its causal structure (mu_probe.SceneGraph); the scene is then
                                  # restored exactly

On the box these experiments run in MU's learned world and hand models (mu_probe.probe). Here the simulator's own
physics answers instead. It is an oracle, for unit checks and for building the rest of the mind before the models are
learned, and it is never used for a result.

Each experiment is compared with doing nothing (the control: what the scene does while the hand holds still), so a
thing settling onto the table is not taken for a thing MU moved. Each experiment:
1. saves the whole physics state;
2. carries out one of the grammar's own verbs on one object, with MU's own body;
3. measures how the object moved;
4. restores the state.

| experiment | relation it gives |
|---|---|
| press X toward each of 8 horizontal directions, and down | free; constrained along an axis, in 3D (a drawer, a button, a window, the tangent of a door's arc where it stands); fixed |
| grasp X and lift | liftable, or unliftable |

Relations use mu_probe's rules, on each push's first motion (a real push runs on), so the same mind reads either source.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from step1.external import mw_objects as MO
from step1.external.mu_probe import SceneGraph, MOVED, LEVEL
from step1.external.mw_grammar import Executor

PUSH = 0.06            # how far an experiment asks the object to move (m)
FIRST = 0.03           # a thing's first motion is read once it has moved this far (m): past a tilt under the hand


def _save(u):
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    st = np.empty(mujoco.mj_stateSize(u.model, spec)); mujoco.mj_getState(u.model, u.data, st, spec)
    return st, (None if u._prev_obs is None else u._prev_obs.copy()), u.curr_path_length


def _restore(u, saved):
    st, prev, n = saved
    mujoco.mj_setState(u.model, u.data, st, mujoco.mjtState.mjSTATE_INTEGRATION); mujoco.mj_forward(u.model, u.data)
    u._prev_obs = prev; u.curr_path_length = n


def _rest(pool, i, steps):
    """What the scene does when MU does nothing (the control experiment): each object's position at every step while the
    hand holds still, (steps + 1, n_obj, 3). A thing settling onto the table is not a thing MU moved. Restores the scene."""
    u = pool.envs[i].unwrapped; n = pool.layout.n_obj; saved = _save(u)
    out = [np.asarray(u._get_pos_objects())[:3 * n].reshape(n, 3).copy()]
    for _ in range(steps):
        u.set_xyz_action(np.zeros(3)); u.do_simulation([-1.0, 1.0], n_frames=u.frame_skip)
        out.append(np.asarray(u._get_pos_objects())[:3 * n].reshape(n, 3).copy())
    _restore(u, saved)
    return np.stack(out)


def _act_in_place(pool, i, k, sentence, goal, steps, first_at=None, rest=None, watch=None):
    """Carry out a sentence on object k of world i toward `goal`, in the live simulator, with no step counted by the
    benchmark. Returns what the sentence did to the object: its displacement (3,) beyond what it would have done at rest
    (`rest`, from _rest), the steps it took, and its first motion (that displacement when it first exceeded `first_at`,
    default MOVED x PUSH, or the whole one if it never did). The caller restores the scene if it must. `watch(u, n)`, if
    given, sees every step (figures)."""
    u = pool.envs[i].unwrapped; first_at = MOVED * PUSH if first_at is None else first_at
    pos = lambda: np.asarray(u._get_pos_objects())[3 * k:3 * k + 3].copy()
    base = (lambda t: rest[min(t, len(rest) - 1), k]) if rest is not None else (lambda t, p0=pos(): p0)
    ex = Executor(sentence, {"target": k}); n = 0; first = None
    for n in range(1, steps + 1):
        O = np.asarray(u._get_obs(), np.float64).copy(); O[36:39] = goal
        S = {key: v[None] for key, v in pool.sense_one(i).items()}
        A = ex.act(MO.objects(O[None], S, n_obj=pool.layout.n_obj), S)
        u.set_xyz_action(A[0, :3]); u.do_simulation([A[0, 3], -A[0, 3]], n_frames=u.frame_skip)
        if watch is not None:
            watch(u, n)
        d = pos() - base(n)
        if first is None and np.linalg.norm(d) > first_at:
            first = d.copy()
        if ex.done[0] or ex.stuck[0]:
            break
    d = pos() - base(n)
    return d, n, (d if first is None else first)


def probe_world(pool, i, dirs=8, steps=160, watch=None):
    """The causal structure of world i (see the module's docstring). `watch(u, n, label)`, if given, sees every imagined
    step (figures)."""
    see = (lambda label: (lambda u_, n_: watch(u_, n_, label))) if watch is not None else (lambda label: None)
    u = pool.envs[i].unwrapped; n = pool.layout.n_obj; g = SceneGraph(n)
    rest = _rest(pool, i, steps); g.steps += steps
    for k in range(n):
        p = np.asarray(u._get_pos_objects())[3 * k:3 * k + 3].copy()
        D = [np.array([math.cos(2 * math.pi * j / dirs), math.sin(2 * math.pi * j / dirs), 0.0]) for j in range(dirs)]
        D.append(np.array([0.0, 0.0, -1.0]))
        disp, first = [], []
        for j, d in enumerate(D):
            saved = _save(u)
            v, used, f = _act_in_place(pool, i, k, [("press", "target")], p + d * PUSH, steps, FIRST, rest,
                                       see(f"press {j + 1} of {len(D) + 1}"))
            disp.append(v); first.append(f); g.steps += used
            _restore(u, saved)
        disp, first = np.stack(disp), np.stack(first)
        moved = np.linalg.norm(disp, axis=-1) > MOVED * PUSH
        if not moved.any():
            g.rel[("fixed", k)] = 1.0
        else:                            # which ways it starts to move, each push counted once
            v = first[moved] / np.linalg.norm(first[moved], axis=-1, keepdims=True)
            w, U = np.linalg.eigh(v.T @ v / len(v)); share = float(w[-1] / max(w.sum(), 1e-12))
            if share > LEVEL:            # along one axis, however many pushes moved it (a door, caught, opens)
                ax = U[:, -1]; g.rel[("constrained", k)] = share
                g.axis[k] = ax * np.sign(ax[np.argmax(np.abs(ax))])
            else:
                g.rel[("free", k)] = float(moved[:dirs].mean())
        saved = _save(u)
        v, used, _ = _act_in_place(pool, i, k, [("grasp", "target"), ("lift", "target")], p + np.array([0, 0, 0.1]),
                                   150, rest=rest, watch=see(f"lift {len(D) + 1} of {len(D) + 1}"))
        rise = v[2]; g.steps += used
        _restore(u, saved)
        if rise > 0.03:
            g.rel[("liftable", k)] = float(min(1.0, rise / 0.04))
        elif not g.has("fixed", k):
            g.rel[("unliftable", k)] = 1.0
    return g
