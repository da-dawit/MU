"""MU's whole mind on the Sawyer (math/19; ADR-E58, E59): play, see, recall by structure and purpose, feel, act,
remember. MU is Dawit Chun's idea.

  memory, gut, steps = play(pool, worlds=[0])          # reward-free play: MU's verbs tried on things, what moved
  memory, gut, steps = grow(["drawer-close-v3", ...])  # play in one scene of each task (one never tested in)
  mind = MWMind(memory, gut); out = mind.attempt(pool, i)   # one episode of a task, with its goal, as the benchmark sets it

**Play** (no reward, no goal). In each scene MU first sees the structure (thought experiments: mw_probe). Then it tries
each of its verbs on each object, in every way the structure allows, one way after another from where the last left
the thing (a drawer pushed shut can then be drawn open):
- press it, from the side away from the way;
- carry it: grasp it and move it that way (sliding it, drawing it, lifting it);
- carry it over: grasp it, raise it clear, and bring it down from above.
A constrained thing is tried along its axis, both ways; a free one toward the body, away, to each side, and up. Every
trial is remembered twice:
- as a story: the scene's graph, the target's role, the sentence, and how far the thing moved the way it was asked
  (its valence);
- as a felt instance in the gut: the thing's kind, the way, the verb, and how it went (bad when nothing moved).
A way is described by the body: toward the arm's root or away, to a side, up or down. So "a thing that slides, drawn
toward me, came" carries to any slider, wherever it stands.

**Acting on a task.**
1. MU sees the target's structure and the way the goal asks it to move.
2. It recalls the stories that map by structure (mu_story) and ranks them by how well their way matches the goal's way
   (purpose) and how well they went. It adds the gut's feeling about each verb here, a bad feeling weighing five times
   a good one (somatic markers, mu_gut). It acts the best sentence with the grammar (mw_grammar).
3. If the sentence gets stuck, or the thing is knocked out of the hand, MU lets go, waits until things are still,
   and takes the next: a change of approach, not more of the same. When every approach has failed once, it goes
   round again, the least bad first.
4. Every try is felt into the gut (how far it brought the thing toward the goal). A try that got stuck is
   frustration: it is written as strongly as MARK, so the next time MU meets this situation that approach comes last
   (one bad outcome is enough: somatic markers). Play has no stakes, so its trials are written at the usual weight.
   The attempt is written as a new story. Memory grows with the robot's life.

What the goal is about is taken here as the movable thing nearest the goal. Inferring it from the reward felt along a
try, and finding a hidden goal (ML45), is the next step (math/19 §2.6). On the box the thought experiments run in MU's
learned models; here the simulator's own physics answers them (mw_probe). Nothing else uses the simulator's insides:
the tries are real steps, and play's steps are counted as the robot's own (reward-free) experience.
"""
from __future__ import annotations

import math

import numpy as np

from step1.external import mu_story as MS
from step1.external import mw_objects as MO
from step1.external.mu_gut import Gut
from step1.external.mu_mind import MARK
from step1.external.mw_grammar import Executor, AT_GOAL
from step1.external.mw_probe import probe_world, _save, _restore, _act_in_place

TRY = 0.08                      # how far a play trial asks a thing to move (m)
DONE = TRY - AT_GOAL            # a trial that moved it this far did what was asked (the verb stops within AT_GOAL)
TRY_STEPS = 200                 # the most steps a play trial may take
VERBS = {"press": [("press", "target")], "carry": [("grasp", "target"), ("carry", "target")],
         "carry_over": [("grasp", "target"), ("carry_over", "target")]}
KINDS = ("free", "constrained", "fixed", "liftable", "unliftable")
SETTLE = 0.02                   # a thing is still below this speed (m/s): after a failed try MU waits for it


def _frame(p, body):
    """The body's directions at p: toward the arm's root (on the table), to its side, and up."""
    t = np.asarray(body, float) - np.asarray(p, float); t[2] = 0.0
    t = t / max(np.linalg.norm(t), 1e-9)
    return t, np.array([-t[1], t[0], 0.0]), np.array([0.0, 0.0, 1.0])


def way(d, p, body):
    """A direction d at p in the body's terms: toward the arm's root (+) or away (-), to a side (either), up (+) or down
    (-)."""
    t, s, z = _frame(p, body)
    return np.array([float(d @ t), abs(float(d @ s)), float(d @ z)])


def ways(g, k, p, body):
    """The ways object k's structure lets it move, tried one after another in play."""
    if g.has("constrained", k):
        ax = np.asarray(g.axis[k], float)
        return [ax, -ax, ax]
    if g.has("free", k):
        t, s, z = _frame(p, body)
        return [t, -t, s, -s, z]
    return []


def felt(g, k, w, verb, fresh=True):
    """Where trying `verb` on object k, the way w (body terms), lies in the gut's felt space; `fresh`: nothing has gone
    wrong yet (a try after a failure starts from a scene the failure disturbed, a different situation)."""
    return np.concatenate([[float(g.has(x, k)) for x in KINDS], w, [float(verb == v) for v in VERBS], [2.0 * fresh]])


def _pos(u, k):
    return np.asarray(u._get_pos_objects())[3 * k:3 * k + 3].copy()


def play(pool, worlds, memory=None, gut=None, task=None, log=None):
    """Reward-free play in the given worlds of a pool (see the module's docstring). Returns the memory, the gut, and the
    steps play took."""
    memory = memory if memory is not None else MS.StoryMemory()
    gut = gut if gut is not None else Gut(bandwidth=0.5)
    task = task or pool.task; steps = 0
    for i in worlds:
        u = pool.envs[i].unwrapped; g = probe_world(pool, i)
        for k in range(g.n):
            for verb, sentence in VERBS.items():
                saved = _save(u)
                for d in ways(g, k, _pos(u, k), pool.body):
                    p = _pos(u, k)
                    moved, n, _ = _act_in_place(pool, i, k, sentence, p + d * TRY, TRY_STEPS); steps += n
                    v = float(np.clip(moved @ d / DONE, -1, 1)); w = way(d, p, pool.body)
                    st = MS.Story(g, roles={"target": k}, sentence=sentence, valence=v,
                                  source=f"{task} world {i} (play)")
                    st.info = dict(way=w, verb=verb, moved=moved)
                    memory.write(st); gut.write(felt(g, k, w, verb), 2 * max(v, 0.0) - 1)
                _restore(u, saved)
        if log:
            log(f"played in {task} world {i}: " + "; ".join(g.describe()))
    return memory, gut, steps


def grow(tasks, seed=1000, memory=None, gut=None, log=None):
    """Reward-free play in one scene of each task, a scene MU is never tested in (`seed`). Returns the memory, the gut
    and the steps play took."""
    from step1.external.mw_pool import MWPool
    steps = 0
    for task in tasks:
        pool = MWPool(1, task, seed=seed); pool.reset([seed])
        memory, gut, n = play(pool, [0], memory, gut, log=log); steps += n; pool.close()
    return memory, gut, steps


class MWMind:
    def __init__(self, memory, gut=None, purpose_w=0.35, good=0.3, gut_w=0.5):
        self.memory = memory; self.gut = gut if gut is not None else Gut(bandwidth=0.5)
        self.purpose_w, self.good, self.gut_w = purpose_w, good, gut_w

    def candidates(self, g, k, w, fresh=True):
        """One sentence per verb, best first. A verb's sentence comes from the story that best maps onto object k by
        structure, weighed by how well it went and by purpose (its way against the goal's way w); the gut's feeling
        about the verb here is added."""
        best = {}
        for st in self.memory.stories:
            if st.valence < self.good or "verb" not in st.info:
                continue
            m = MS.map_story(st, g, target=k)
            fit = m.score / max(MS.map_story(st, st.graph, target=st.roles["target"]).score, 1e-9)
            if fit < 0.5:
                continue
            purpose = math.exp(-float(((st.info["way"] - w) ** 2).sum()) / (2 * self.purpose_w ** 2))
            sc, verb = fit * st.valence * purpose, st.info["verb"]
            if verb not in best or sc > best[verb][0]:
                best[verb] = (sc, st)
        out = []
        for verb, (sc, st) in best.items():
            v, mass, _ = self.gut.value(felt(g, k, w, verb, fresh)[None])
            v, near = float(v[0]), float(min(1.0, mass[0]))
            out.append((sc + (MARK * v * near if v < 0 else self.gut_w * v * near), st))
        return sorted(out, key=lambda x: -x[0])

    def attempt(self, pool, i, O=None, budget=500, watch=None):
        """One episode of the task in world i, from its reset, as the benchmark sets it (see the module's docstring).
        O: the reset's observation of world i (1, 39). Success is Meta-World's own, at any step. `watch(u, what)`, if
        given, sees every real step, with what MU is doing (figures)."""
        u = pool.envs[i].unwrapped; g = probe_world(pool, i)
        O = pool._hide(np.asarray(u._get_obs(), np.float64)[None].copy()) if O is None else \
            np.asarray(O, np.float64).reshape(1, -1).copy()
        goal = O[0, MO.GOAL].copy(); P = np.stack([_pos(u, j) for j in range(g.n)])
        movable = [j for j in range(g.n) if not g.has("fixed", j)] or list(range(g.n))
        k = min(movable, key=lambda j: np.linalg.norm(P[j] - goal))           # what the goal is about (see above)
        D = goal - P[k]; w = way(D / max(np.linalg.norm(D), 1e-9), P[k], pool.body)
        tried, t, won, first, last, v, round_ = [], 0, False, -1, None, 0.0, []
        while t < budget and not won:                    # the best approach not yet tried, felt afresh after each try
            ranked = [c for c in self.candidates(g, k, w, fresh=not tried) if c[1].info["verb"] not in round_]
            if not ranked and round_:                    # every approach has failed once: go round again, the least
                round_ = []; continue                    # bad first, from where things now are
            if not ranked:
                break
            round_.append(ranked[0][1].info["verb"])
            st = ranked[0][1]; verb = st.info["verb"]; tried.append(verb); last = st
            ex = Executor(st.sentence, {"target": k}); S = {key: x[None] for key, x in pool.sense_one(i).items()}
            x0 = O[0, MO.OBJ[k][0]].copy()
            while t < budget and not (ex.done[0] or ex.stuck[0]) and not won:
                A = ex.act(MO.objects(O, S, n_obj=pool.layout.n_obj), S)
                O, R, done, info, S = pool.step_one(i, A[0]); t += 1
                if info["success"] > 0:
                    won, first = True, t
                if watch is not None:
                    watch(u, dict(t=t, verb=verb, analog=st.source, tries=len(tried), won=won, graph=g))
            x1 = O[0, MO.OBJ[k][0]]
            prog = (np.linalg.norm(goal - x0) - np.linalg.norm(goal - x1)) / max(np.linalg.norm(goal - x0), 1e-9)
            v = 1.0 if won else 0.0 if ex.stuck[0] else float(np.clip(prog, 0.0, 1.0))
            self.gut.write(felt(g, k, w, verb, fresh=len(tried) == 1), 2 * v - 1,    # how it felt: a try stuck on a
                           MARK if ex.stuck[0] and not won else 1.0)                # task is frustration (MARK)
            still = 0                                    # after a failed try, let go and wait until things are still
            while not won and t < budget and still < 3:
                x_before = O[0, MO.OBJ[k][0]].copy()
                O, R, done, info, S = pool.step_one(i, np.array([0, 0, 0, -1.0], np.float32)); t += 1
                still = still + 1 if np.linalg.norm(O[0, MO.OBJ[k][0]] - x_before) < SETTLE * MO.DT else 0
                if info["success"] > 0:
                    won, first = True, t
                if watch is not None:
                    watch(u, dict(t=t, verb="wait", analog=st.source, tries=len(tried), won=won, graph=g))
        if last is not None:                                                  # the attempt itself becomes a story
            st = MS.Story(g, roles={"target": k}, sentence=list(last.sentence), valence=v, source=f"{pool.task} world {i}")
            st.info = dict(way=w, verb=tried[-1], moved=O[0, MO.OBJ[k][0]] - P[k]); self.memory.write(st)
        return dict(success=won, first=first, steps=t, tried=tried, target=k, graph=g.describe(), scene=g,
                    imagined=g.steps, analog=last.source if last is not None else "", way=w)
