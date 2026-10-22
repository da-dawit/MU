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

**Imagining the end** (`goal_relations`). For a free thing, MU also imagines it elsewhere, still, with no time
passing, and feels what it would cut into (anything but its own hand):
| experiment | relation it gives |
|---|---|
| lower it at the goal until it meets something | goal_in_air (nothing under the goal); goal_inside (the goal lies under what the lowering meets: in a hole in a wall, under an overhang); else goal_level, goal_raised or goal_sunken: the goal rests on something level with where the thing rests now, higher (a shelf, a box), or lower (a bin, a pit) |
| carry it straight to the goal | straight_clear, or straight_blocked |
| carry it up clear of both, across, and down onto the goal | over_clear, or over_blocked |
| at an impasse (`detour`): carry it beside the obstacle, either side, ever farther | the point to pass, or none |
The same lowering at many places finds the surfaces of a scene: where play sets its own goals (mw_mind).
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from step1.external import mw_objects as MO
from step1.external.mu_probe import SceneGraph, MOVED, LEVEL
from step1.external.mw_grammar import Executor

PUSH = 0.06            # how far an experiment asks the object to move (m)
SHORT = 80             # an experiment's push done for real, in a group from a clean start, takes at most this many steps
FIRST = 0.03           # a thing's first motion is read once it has moved this far (m): past a tilt under the hand
CUT = 0.004            # an imagined thing meets something when it would cut this deep into it (m)
DEEP = 0.015           # a way is blocked where the thing would cut this deep: an edge clipped is passed, a board is not
STEP = 0.01            # imagined positions are this far apart along a way, or down a lowering (m)
TOP = 0.45             # lowerings start this high (m)
RISE = 0.03            # a surface this much higher or lower than where the thing rests is raised or sunken (m)
AIR = 0.04             # a goal this far above the surface under it is in the air (m)
UP = 0.06              # carried over, a thing goes this high above the higher of its place and its goal (m)
GOAL_KINDS = ("goal_level", "goal_raised", "goal_sunken", "goal_inside", "goal_in_air", "straight_clear",
              "straight_blocked", "over_clear", "over_blocked")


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


def _act_in_place(pool, i, k, sentence, goal, steps, first_at=None, rest=None, watch=None, rests=False, via=None):
    """Carry out a sentence on object k of world i toward `goal`, in the live simulator, with no step counted by the
    benchmark. Returns what the sentence did to the object: its displacement (3,) beyond what it would have done at rest
    (`rest`, from _rest), the steps it took, and its first motion (that displacement when it first exceeded `first_at`,
    default MOVED x PUSH, or the whole one if it never did). The caller restores the scene if it must. `watch(u, n)`, if
    given, sees every step (figures)."""
    u = pool.envs[i].unwrapped; first_at = MOVED * PUSH if first_at is None else first_at
    pos = lambda: np.asarray(u._get_pos_objects())[3 * k:3 * k + 3].copy()
    base = (lambda t: rest[min(t, len(rest) - 1), k]) if rest is not None else (lambda t, p0=pos(): p0)
    ex = Executor(sentence, {"target": k}, rests=rests, via=via); n = 0; first = None
    O = np.asarray(u._get_obs(), np.float64).copy(); S = {key: v[None] for key, v in pool.sense_one(i).items()}
    for n in range(1, steps + 1):
        Og = O.copy(); Og[36:39] = goal                                  # the executor's view: the goal it is given
        A = ex.act(MO.objects(Og[None], S, n_obj=pool.layout.n_obj), S)
        u.set_xyz_action(A[0, :3]); u.do_simulation([A[0, 3], -A[0, 3]], n_frames=u.frame_skip)
        O2 = np.asarray(u._get_obs(), np.float64).copy(); S2 = {key: v[None] for key, v in pool.sense_one(i).items()}
        if pool.recorder is not None:                                    # MU's experience, written down
            pool.recorder.add(pool, O[None], S, A[0], O2[None], S2)
        O, S = O2, S2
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
            else:                        # it moves more than one way: free (walls may stop some pushes)
                g.rel[("free", k)] = 1.0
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


def _free(pool, i, k):
    """Object k's free joint in world i: (its qpos address, its body), or None. Only a free thing can be imagined
    elsewhere."""
    m = pool.envs[i].unwrapped.model
    for b in sorted(pool.objs[i][k]):
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                return int(m.jnt_qposadr[j]), b
    return None


class Imagine:
    """A free thing of world i imagined at other places, still, with no time passing (see the module's docstring).
    Positions are of the thing's own point (Meta-World's object position). Call done() to put the scene back."""

    def __init__(self, pool, i, k):
        u = pool.envs[i].unwrapped; self.u, self.m, self.d = u, u.model, u.data
        self.adr, b = _free(pool, i, k)
        self.mine = {g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in pool.objs[i][k]}
        self.hand = {g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in pool.robot}
        self.p0 = np.asarray(u._get_pos_objects())[3 * k:3 * k + 3].copy()
        self.offset = self.p0 - self.d.xpos[b]; self.saved = _save(u); self.n = 0

    def cut(self, p):
        """How deep the thing would cut into anything but the hand, its point at p (m)."""
        self.d.qpos[self.adr:self.adr + 3] = np.asarray(p) - self.offset
        mujoco.mj_forward(self.m, self.d); self.n += 1; deepest = 0.0
        for c in range(self.d.ncon):
            con = self.d.contact[c]; a, b = con.geom1 in self.mine, con.geom2 in self.mine
            if a != b and (con.geom2 if a else con.geom1) not in self.hand:
                deepest = max(deepest, -float(con.dist))
        return deepest

    def surface(self, xy):
        """Lowered at xy from high up, where its point stops: the height at which it would rest there."""
        for z in np.arange(TOP, -0.1, -STEP):
            if self.cut([xy[0], xy[1], z]) > CUT:
                return float(z + STEP)
        return -0.1

    def clear(self, a, b, spare=0.02):
        """Whether the thing could pass from a to b without cutting into anything, sparing its start and its end."""
        a, b = np.asarray(a, float), np.asarray(b, float); L = float(np.linalg.norm(b - a))
        for s in np.arange(spare, L - spare, STEP):
            if self.cut(a + (b - a) * s / L) > DEEP:
                return False
        return True

    def done(self):
        _restore(self.u, self.saved)


def goal_relations(pool, i, k, goal):
    """The goal's situation for free object k of world i (see the module's docstring): {relation: 1.0}, empty for a
    thing that is not free. Also the number of imagined placements."""
    if _free(pool, i, k) is None:
        return {}, 0
    im = Imagine(pool, i, k); p, goal = im.p0, np.asarray(goal, float)
    here, there = im.surface(p[:2]), im.surface(goal[:2])
    if goal[2] - there > AIR:
        out = {"goal_in_air": 1.0}
    elif goal[2] < there - RISE:                 # under what a lowering meets first: in a hole, under an overhang
        out = {"goal_inside": 1.0}
    elif there - here > RISE:
        out = {"goal_raised": 1.0}
    elif there - here < -RISE:
        out = {"goal_sunken": 1.0}
    else:
        out = {"goal_level": 1.0}
    out["straight_clear" if im.clear(p, goal) else "straight_blocked"] = 1.0
    high = max(p[2], goal[2]) + UP; a, b = np.array([p[0], p[1], high]), np.array([goal[0], goal[1], high])
    over = im.clear(p, a) and im.clear(a, b, spare=0.0) and im.clear(b, goal)
    out["over_clear" if over else "over_blocked"] = 1.0
    im.done()
    return out, im.n


def detour(pool, i, k, goal, sides=(0.12, 0.2, 0.3)):
    """When the ways straight and over are blocked: a way around, to one side of the obstacle. MU imagines the thing
    passing through a point beside the middle of the straight way (either side, ever farther, at the higher of the two
    heights, then higher still), and keeps the first from which both legs are clear. Returns that point, or None."""
    if _free(pool, i, k) is None:
        return None
    im = Imagine(pool, i, k); p, goal = im.p0, np.asarray(goal, float)
    d = goal[:2] - p[:2]; n = np.linalg.norm(d); side = np.array([-d[1], d[0]]) / max(n, 1e-9)
    mid = (p[:2] + goal[:2]) / 2; found = None
    for lift in (0.0, UP):
        for D in sides:
            for sgn in (1, -1):
                w = np.array([*(mid + sgn * side * D), max(p[2], goal[2]) + lift])
                if im.clear(p, w) and im.clear(w, goal):
                    found = w; break
            if found is not None:
                break
        if found is not None:
            break
    im.done()
    return found


def with_goal(g, k, rel):
    """A copy of scene graph g with object k's goal relations added."""
    h = SceneGraph(g.n, dict(g.rel), dict(g.axis), g.steps)
    for r, v in rel.items():
        h.rel[(r, k)] = v
    return h


def _read_structure(g, k, disp, first, rise):
    """What probe_world concludes about object k from its pushes (displacement and first motion of each) and its lift."""
    disp, first = np.stack(disp), np.stack(first)
    moved = np.linalg.norm(disp, axis=-1) > MOVED * PUSH
    if not moved.any():
        g.rel[("fixed", k)] = 1.0
    else:
        v = first[moved] / np.linalg.norm(first[moved], axis=-1, keepdims=True)
        w, U = np.linalg.eigh(v.T @ v / len(v)); share = float(w[-1] / max(w.sum(), 1e-12))
        if share > LEVEL:
            ax = U[:, -1]; g.rel[("constrained", k)] = share
            g.axis[k] = ax * np.sign(ax[np.argmax(np.abs(ax))])
        else:
            g.rel[("free", k)] = 1.0
    if rise > 0.03:
        g.rel[("liftable", k)] = float(min(1.0, rise / 0.04))
    elif not g.has("fixed", k):
        g.rel[("unliftable", k)] = 1.0


class ProbeReal:
    """probe_world's experiments done for real, inside a benchmark's episodes (OBS 5.172): every step is the
    benchmark's own (counted, rewarded, on its clock), nothing is saved or restored. The pushes come in opposite pairs,
    so a thing stays near where it was; each starts from wherever the thing now is. The experiments go on across
    episodes: the benchmark's reset at the start of each is the only thing that puts the scene back.

      pr = ProbeReal(n_obj)
      used = pr.run(pool, i, budget, sense)     # as many experiments as `budget` steps allow; sense(O, R) every step
      if pr.done: g = pr.graph()                 # the structure, read as probe_world reads it
    """
    ORDER = (0, 4, 1, 5, 2, 6, 3, 7, 8)          # opposite level pushes in pairs, then down
    FEW = (0, 4, 2, 6, 8)                        # targeted: +x, -x, +y, -y, and down (a thing on a vertical path)

    def __init__(self, n_obj, dirs=8, steps=160, doubt=None, base=None, how=None):
        """doubt: {thing: {"kind": bool, "lift": bool}}, what MU's models were unsure of (mw_imagine.probe_learned):
        only that is tested (a lift, or four pushes), each group from the clean start of an episode, and `base` (the
        imagined graph) keeps the rest. Without it, every experiment of probe_world, chained."""
        self.n, self.steps, self.base = n_obj, steps, base
        self.how = how            # how(k, verb, d, p) -> (theta, frame): the way to press or grasp, learned (mw_motor)
        D = [np.array([math.cos(2 * math.pi * j / dirs), math.sin(2 * math.pi * j / dirs), 0.0]) for j in range(dirs)]
        self.D = D + [np.array([0.0, 0.0, -1.0])]
        if doubt == "all":                       # everything tested again (models can be wrong and sure):
            self.groups = [[(k, "lift")] for k in range(n_obj)] + \
                [[(k, j) for j in self.FEW] for k in range(n_obj)]   # a lift, then five short pushes, each group
            doubt = {k: dict(kind=True, lift=True) for k in range(n_obj)}   # from a clean start
        if doubt is None:
            self.groups = [[(k, j) for j in list(self.ORDER) + ["lift"]] for k in range(n_obj)]
        elif not hasattr(self, "groups"):        # a lift alone, then the pushes alone: each from a clean start
            self.groups = [[(k, "lift")] for k in range(n_obj) if doubt[k]["lift"]] + \
                [[(k, j) for j in self.FEW] for k in range(n_obj) if doubt[k]["kind"]]
        self.plan = [x for gr in self.groups for x in gr]
        self.doubt = doubt
        self.res = {k: dict(disp=[], first=[], rise=None) for k in range(n_obj)}
        self.used = 0

    @property
    def done(self):
        return not self.plan

    def _act(self, pool, i, k, sentence, goal, steps, budget, sense):
        u = pool.envs[i].unwrapped; pos = lambda: np.asarray(u._get_pos_objects())[3 * k:3 * k + 3].copy()
        p0 = pos(); th = F = None
        if self.how is not None:                                           # with learned motor skills
            d = np.asarray(goal, float) - p0; d = d / max(np.linalg.norm(d), 1e-9)
            th, F = self.how(k, "press" if sentence[0][0] == "press" else "carry", d, p0)
        ex = Executor(sentence, {"target": k}, theta=th, frame=F); first = None; n = 0
        O, S = pool._last[i]
        while n < min(steps, budget):
            Og = O.copy(); Og[0, MO.GOAL] = goal                           # the executor's view: its own target
            A = ex.act(MO.objects(Og, S, n_obj=pool.layout.n_obj), S)
            O, R, d, info, S = pool.step_one(i, A[0]); n += 1
            if sense is not None:
                sense(O, R)
            dd = pos() - p0
            if first is None and np.linalg.norm(dd) > FIRST:
                first = dd.copy()
            if d or ex.done[0] or ex.stuck[0]:
                break
        for _ in range(min(10, max(0, budget - n))):                       # let go, and let it settle
            O, R, d, info, S = pool.step_one(i, np.array([0, 0, 0.3, -1.0], np.float32)); n += 1
            if sense is not None:
                sense(O, R)
            if d:
                break
        dd = pos() - p0
        return dd, n, (dd if first is None else first)

    def run(self, pool, i, budget, sense=None):
        """Experiments for as many steps as `budget` allows (it never starts an episode). With doubts, one group per
        call: called at the start of an episode, each group begins from the scene as the benchmark reset it. Returns
        the steps used."""
        u = pool.envs[i].unwrapped; used = 0
        if self.doubt is not None and self.groups:
            need = sum((150 if j == "lift" else SHORT) + 10 for _, j in self.groups[0])
            if budget < need:
                return 0
            group = self.groups.pop(0); self.plan = [x for gr in self.groups for x in gr]
            for k, j in group:
                p = np.asarray(u._get_pos_objects())[3 * k:3 * k + 3].copy()
                if j == "lift":
                    v, n, _ = self._act(pool, i, k, [("grasp", "target"), ("lift", "target")],
                                        p + np.array([0, 0, 0.1]), 150, budget - used, sense)
                    self.res[k]["rise"] = float(v[2])
                else:
                    v, n, f = self._act(pool, i, k, [("press", "target")], p + self.D[j] * PUSH, SHORT,
                                        budget - used, sense)
                    self.res[k]["disp"].append(v); self.res[k]["first"].append(f)
                used += n
            self.used += used
            return used
        while self.plan and budget - used >= (150 if self.plan[0][1] == "lift" else self.steps) + 10:  # (whole)
            k, j = self.plan[0]; p = np.asarray(u._get_pos_objects())[3 * k:3 * k + 3].copy()
            if j == "lift":
                v, n, _ = self._act(pool, i, k, [("grasp", "target"), ("lift", "target")], p + np.array([0, 0, 0.1]),
                                    150, budget - used, sense)
                self.res[k]["rise"] = float(v[2])
            else:
                v, n, f = self._act(pool, i, k, [("press", "target")], p + self.D[j] * PUSH, self.steps,
                                    budget - used, sense)
                self.res[k]["disp"].append(v); self.res[k]["first"].append(f)
            used += n; self.plan.pop(0)
        self.used += used
        return used

    def graph(self):
        if self.doubt is None:
            g = SceneGraph(self.n); g.steps = self.used
            for k in range(self.n):
                r = self.res[k]
                _read_structure(g, k, r["disp"] or [np.zeros(3)], r["first"] or [np.zeros(3)], r["rise"] or 0.0)
            return g
        import copy as _copy
        g = _copy.deepcopy(self.base); g.steps = getattr(g, "steps", 0) + self.used
        for k in range(self.n):                                  # what was tested replaces what was imagined
            r = self.res[k]
            if r["disp"]:
                for key_ in [x for x in list(g.rel) if x[1] == k and x[0] in ("fixed", "constrained", "free")]:
                    del g.rel[key_]
                g.axis.pop(k, None) if hasattr(g.axis, "pop") else None
                t = SceneGraph(self.n); _read_structure(t, k, r["disp"], r["first"], 0.0)
                for key_, val in t.rel.items():
                    if key_[1] == k and key_[0] in ("fixed", "constrained", "free"):
                        g.rel[key_] = val
                if k in t.axis:
                    g.axis[k] = t.axis[k]
            if r["rise"] is not None:
                for key_ in [x for x in list(g.rel) if x[1] == k and x[0] in ("liftable", "unliftable")]:
                    del g.rel[key_]
                if r["rise"] > 0.03:
                    g.rel[("liftable", k)] = float(min(1.0, r["rise"] / 0.04))
                elif not g.has("fixed", k):
                    g.rel[("unliftable", k)] = 1.0
        return g
