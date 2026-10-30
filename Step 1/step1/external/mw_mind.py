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
from step1.external.mw_feel import MIN_VOTES
from step1.external.mw_probe import (probe_world, _save, _restore, _act_in_place, _free, Imagine, goal_relations,
                                     with_goal, detour, GOAL_KINDS, RISE)

TRY = 0.08                      # how far a play trial asks a thing to move (m)
DONE = TRY - AT_GOAL            # a trial that moved it this far did what was asked (the verb stops within AT_GOAL)
TRY_STEPS = 200                 # the most steps a play trial may take
GOALS = 8                       # goals play sets itself for each free thing
GOAL_STEPS = 300                # the most steps a trial toward a self-set goal may take
REACHED = 0.04                  # a self-set goal is reached within this (m)
VERBS = {"press": [("press", "target")], "carry": [("grasp", "target"), ("carry", "target")],
         "carry_over": [("grasp", "target"), ("carry_over", "target")],
         "carry_around": [("grasp", "target"), ("carry_around", "target")]}   # around: only where imagination finds a way
KINDS = ("free", "constrained", "fixed", "liftable", "unliftable")
SETTLE = 0.02                   # a thing is still below this speed (m/s): after a failed try MU waits for it
import os as _os
GUT_LOCAL = _os.environ.get("MU_GUT_LOCAL", "0") == "1"   # frustration felt here is strong, felt elsewhere a gentle
                                                         # prior (OBS 5.176)
LESION = set(_os.environ.get("MU_LESION", "").split(",")) - {""}   # lesions, for measuring what each part buys:
                                       # "gut": no felt value of an approach (the emotion lesion); "analogy": stories are
                                       # recalled whatever their structure, so no isomorphic mapping chooses among them
STORY = _os.environ.get("MU_STORY", "best")    # the episode's story: its best try, or (ablation) its last
END = _os.environ.get("MU_END", "felt")        # imagining the end: "sim" (the simulator's geometry), "felt" (what
                                               # MU has felt by touch, mw_felt: nothing from the simulator) or "off"
TOUCH_NEAR = 0.04               # with END "felt": the belief needs a felt place this near before MU trusts the map there
TOUCH_SPARE = 150               # ... and MU touches only while this many steps of the episode are left for acting
PROBE_SPARE = 20                # an experiment done for real may use the episode but for this many steps
TOUCH_VISIBLE = 120             # with the goal shown (one episode, every step counted), touch for at most this many
TOUCH_WAY = int(_os.environ.get("MU_TOUCH_WAY", "4"))   # ... places felt along the way to the goal (and 4 around it)
PROBE_FEEL = _os.environ.get("MU_PROBE_FEEL", "0") == "1"   # the experiments' moments feed goals from feel too (off:
                                                             # pushed every way and lifted out of a hole, they misled
                                                             # it; pick-out-of-hole 3/30 with, 28/30 without, OBS 5.174)
TARGETED = _os.environ.get("MU_TARGETED", "all")   # honest experiments: "all" re-tests everything in two groups from
                                                    # clean starts (a lift; five short pushes); "doubt" only what the
                                                    # models doubted; "chain" every probe_world push, chained
STRUCTURE = _os.environ.get("MU_STRUCTURE", "probe")   # how MU comes to know what each thing is: "probe" (its
                                                     # models, and experiments where they are unsure: UNSURE,
                                                     # REAL_EXPERIMENT), or "act": felt while acting, no experiments.
                                                     # Free unless its models strongly agree otherwise, and after each
                                                     # episode re-read from how each thing moved (_feel_structure,
                                                     # OBS 5.195): a drawer is felt to slide one way when it is pulled
BOUT = 0.015                    # ... a bout of motion: the thing went this far in one go (m)
BOUTS = 3                       # ... and this many bouts, all along one line, make it constrained (if they disagree: free)
ALIGN = 0.9                     # ... along one line: each bout within this cosine of the common axis
SEEN_CLEAR = _os.environ.get("MU_SEEN_CLEAR", "0") == "1"   # a thing carried over goes above the highest thing MU
                                                           # sees under its way (a bin's rim, a wall), not only above
                                                           # the goal (mw_see.SeenMap.path_top, OBS 5.209)
UNSURE = _os.environ.get("MU_UNSURE", "experiment")   # with learned models, unsure of a scene: "experiment" (as
                                                       # REAL_EXPERIMENT says), or "free": no experiment; a thing is
                                                       # constrained or fixed only if 4 of 5 believable members say so,
                                                       # else free (mw_imagine.free_unless_sure, OBS 5.195)
REAL_EXPERIMENT = _os.environ.get("MU_REAL_EXPERIMENT", "honest")   # with learned models, where unsure: "1"
                                                               # experiment, paid for in steps (the scene restored
                                                               # after); "honest": experiment in the episodes' own
                                                               # steps, nothing restored (ProbeReal); "0": trust
                                                               # imagination
AROUND_ON = _os.environ.get("MU_AROUND", "0") == "1"   # a way around at an impasse: off (it costs more than it gains, OBS 5.166)
FELT_STALL = _os.environ.get("MU_FELT_STALL", "0") == "1"   # an unended episode: a stall near the goal is no failure
                                                             # (off: it cost 13 of 120 on the dev split, OBS 5.170)
ARRIVED = 0.9                   # ... near: the try closed this share of the way to where MU believes the goal is
FELT_SUCCESS = 0.99             # valence "success": a try that felt this close to what success feels like succeeded
                                # (0.95 also took near misses, a button 9.86 of 10, for success)
SIDES_ON = _os.environ.get("MU_SIDES", "0") == "1"   # press learns its side by trial and error, for each thing (OBS
                                                       # 5.170; off: 139 -> 122 of 240 on the dev split)
REAIM = 20                      # steps between thinking again about where a hidden goal is
FEEL_AROUND = 0.03              # in adaptation, MU feels this far each way around where it believes the goal is (m)
AROUND = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
TRY_THING = 600                 # steps of adaptation MU spends trying to move a thing before it gives up on it
UNMET = 0.9                     # felt below this share of what success feels like, MU is not there yet
WIDEST = 3                      # ... and after each fruitless round of feeling around, it looks twice as wide (to 8x)
AIM_MOVED = 0.03                # a belief about the goal that moved this far is a new aim (m)
AROUND_FIX = _os.environ.get("MU_AROUND_FIX", "0") == "1"   # feeling around moves on when the thing is held still,
                                                             # carried across episodes (off: 204 -> 173 of 300, OBS
                                                             # 5.171; with SATISFY, only while unsatisfied)
HELD = 0.05                     # ... the hand is at the thing within this (m)
STILL_AIM = 0.005               # ... and it moved less than this since the last aim: as near as it will go
AROUND_DONE = _os.environ.get("MU_AROUND_DONE", "0") == "1"   # feeling around moves on also when the verb is done
                                                             # where it was sent (its own felt event), not when the
                                                             # thing is merely still: that cut off persistence
AROUND_KEEP = _os.environ.get("MU_AROUND_KEEP", "0") == "1"   # ... and its order of ways carries across episodes
SATISFY = _os.environ.get("MU_SATISFY", "0") == "1"   # search further only while the task has not yet felt like
                                                      # success (felt_success, learned in practice)
PATTERN = _os.environ.get("MU_PATTERN", "0") == "1"   # after a round of feeling around, go further the warmest way
PATTERN_MAX = 3                 # ... 2, 4, then 8 times FEEL_AROUND beyond the belief, while it keeps getting warmer
EVAL_SEARCH = _os.environ.get("MU_EVAL_SEARCH", "1") == "1"   # without the reward: the verb is done where MU
                                                             # believed the goal is and nothing happened, so it searches
                                                             # near it (OBS 5.171: 204 -> 205 of 300; handle-pull-side 30)
SEARCH = (0.03, 0.06)           # ... how far: a free thing each way at these; a thing on a path along it (and 0.09)
SEARCH_DOWN = _os.environ.get("MU_SEARCH_DOWN", "0") == "1"   # ... down first, then level, then up
SEARCH_HOLD = _os.environ.get("MU_SEARCH_HOLD", "0") == "1"   # ... a thing still in the hand is moved, not let go
SEARCH_KEEP = _os.environ.get("MU_SEARCH_KEEP", "1") == "1"   # ... the search goes on across evaluation episodes
                                                               # (OBS 5.171: 205 -> 212 of 300, CI above zero)
POINT = _os.environ.get("MU_POINT", "0") == "1"   # in practice, the parent points to where the goal is when called
REMEMBER = _os.environ.get("MU_REMEMBER", "0")   # what felt like success, MU does again (below): "place" goes where
                                                  # the thing was then; "try" repeats the try (verb and aim); "0" off
WON = 0.99                      # ... felt like success: a reward this close to what success felt like in practice
INSIGHT = _os.environ.get("MU_INSIGHT", "1") == "1"   # a success MU did not understand is explained by
                                                     # experiment, and only a cause that replicated is acted on
                                                     # (mw_insight, OBS 5.176: +0.038 [+0.010, +0.070], 200 goals)
TEST_FULL = 400                 # ... an episode with fewer steps left than this to act is no fair test
REPEAT = _os.environ.get("MU_REPEAT", "0") == "1"   # in evaluation, MU first does again the adaptation episode
                                                   # that felt best, motion for motion (mw_repeat: the circular
                                                   # reaction, OBS 5.213); if that does not work, as before
JUMP = _os.environ.get("MU_JUMP", "0") == "1"   # the MU jump: stuck, MU re-describes what the goal is (mw_jump)
DONE_USE = _os.environ.get("MU_DONE_USE", "felt")   # what "done" (mw_done) is for: "felt" a moment that feels done
                                                    # is success for insight (OBS 5.180: no gain); "brake" it only
                                                    # keeps MU from jumping when it may be done already (OBS 5.185)
                                # ... a task maybe done: some moment felt like done by the concept's own standard
                                # (mw_done.Done.feels: SURE of the named experience near it, enough of it near)
JUMP_REGRET = _os.environ.get("MU_JUMP_REGRET", "0") == "1"
BRAKE_N = int(_os.environ.get("MU_BRAKE_N", "1"))   # the brake holds once "done" has been felt in this many
                                                    # adaptation episodes (2: it must replicate, as a cause must for
                                                    # insight; a one-off feeling of done does not stop a needed jump)
                                                  # ... and jumps that brought nothing are undone before
                                                  # evaluation: back to what it believed before jumping
RELATE_LESION = _os.environ.get("MU_RELATE_LESION", "0") == "1"   # analogy without structure mapping (mw_relate)
RELATE_PRIOR = _os.environ.get("MU_RELATE_PRIOR", "0")   # isomorphic thinking from the first episode: a free thing
                                                 # is brought where the goals of scenes like this one stood, mapped
                                                 # onto this one (mw_relate), in turn with places seen: "1" every
                                                 # episode anew (OBS 5.189: it misled); "2" each such place a
                                                 # hypothesis tried once in the task, dropped if the thing cannot be
                                                 # brought there (analogy proposes, experience disposes)
HYP_GIVE_UP = 3                 # ... with "2": aims (REAIM steps each) at an analogy's place before it is dropped
SCHEMA = _os.environ.get("MU_SCHEMA", "0")   # schema experiments (mw_relate.induce): stuck, MU first tries where what
                                # the goals of different tasks shared puts this goal (the jump's `analogy`), as an
                                # experiment in quarantine (_live): "1"; "lesion" as many places, at random in reach;
                                # "0" off (the jump's analogy as before: single explanations, mw_relate.analogies)
SCHEMA_EPISODES = 2             # ... an experiment lasts at most this many adaptation episodes
SCHEMA_AIMS = 3                 # ... and leaves a place after this many aims at it (REAIM steps each), or when the
                                # thing is there; once the reward has felt like success, it stays where it is
PLACES = _os.environ.get("MU_PLACES", "seen")   # where a free thing could go, at test time: "seen" (spots of what MU
                                                # sees, mw_see), "learned" (the places that look like where things
                                                # went, from the parent's pointing in practice), "sim" (imagined in a
                                                # copy of the simulator: before OBS 5.181, not honest)
RESTS = {"goal_level", "goal_raised", "goal_sunken", "goal_inside"}   # the goal rests on something: set things down
MOTOR = _os.environ.get("MU_MOTOR", "designed")   # how the verbs are done: "designed" (mw_grammar's constants),
                                                  # "learned" (in play, by felt trial and error, and chosen by the
                                                  # gut: mw_motor, OBS 5.190), "random" (a new way every try: the floor)
HONEST = _os.environ.get("MU_HONEST", "0") == "1"   # play and practice with nothing from the simulator's insides:
                                                    # MU looks (mw_see), experiments for real, and starts each try
                                                    # from the benchmark's reset (play_honest); without models,
                                                    # practice's experiments are real too (see)
HONEST_PLAY = _os.environ.get("MU_HONEST_PLAY", "1" if HONEST else "0") == "1"           # (each half alone, for
HONEST_PRACTICE = _os.environ.get("MU_HONEST_PRACTICE", "1" if HONEST else "0") == "1"   # finding what costs: OBS 5.192)
PLAY_TRIALS = int(_os.environ.get("MU_PLAY_TRIALS", "2"))   # honest play: tries of each verb toward each goal
LIFT_TRIES = int(_os.environ.get("MU_LIFT_TRIES", "6"))     # ... tries to lift a thing before it is unliftable
POKE = 100                      # ... steps of a poke, each way, to see what a thing is
POKE_INNATE = _os.environ.get("MU_POKE_INNATE", "1") == "1"   # pokes that ask what a thing is are innate (a
                                # reflexive push from behind, the same each time), not babbled: with babbled pokes each
                                # life's models were never sure of a scene (OBS 5.192). Skill is babbled where it is
                                # learned: grasps, and the verbs toward goals
POKE_REPEATS = int(_os.environ.get("MU_POKE_REPEATS", "0"))   # ... and how many more times each thing is poked
                                # every way (recorded for the world models, which learn imagination from pokes: OBS 5.173)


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


SIDES = [np.array([math.cos(2 * math.pi * j / 8), math.sin(2 * math.pi * j / 8), 0.0]) for j in range(8)] + \
    [np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])]      # the sides a press may come from, besides behind
PRIOR, PRIOR_MASS = 0.2, 1.0    # a press from behind is worth PRIOR before it is felt, as if felt PRIOR_MASS times (a
                                # push from behind is how a thing is sent somewhere); another side, what behind is felt
                                # to be worth (within +-PRIOR) less PRIOR times how far it stands from behind (0 to 2)


def felt(g, k, w, verb, fresh=True):
    """Where trying `verb` on object k, the way w (body terms), lies in the gut's felt space: the thing's kind, its
    goal's situation, the way, the verb, and `fresh` (nothing has gone wrong yet: a try after a failure starts from a
    scene the failure disturbed, a different situation)."""
    return np.concatenate([[float(g.has(x, k)) for x in KINDS + GOAL_KINDS], w, [float(verb == v) for v in VERBS],
                           [2.0 * fresh]])


def _new_fmap():
    from step1.external.mw_felt import FeltMap
    return FeltMap()


def _pos(u, k):
    return np.asarray(u._get_pos_objects())[3 * k:3 * k + 3].copy()


def own_goals(pool, i, k, rng, n=GOALS):
    """Goals play sets itself for free object k of world i: where imagination says the thing could rest, found by
    lowering it at random places of the reach (the table, the tops of things, pits), the most unusual first, and places
    in the air. Autotelic play: the goals are MU's own, with no reward (Colas et al. 2022)."""
    im = Imagine(pool, i, k); here = im.surface(im.p0[:2])
    xy = np.stack([rng.uniform(-0.25, 0.25, 4 * n), rng.uniform(0.45, 0.9, 4 * n)], 1)
    h = np.array([im.surface(q) for q in xy]); im.done()
    found = [j for j in range(len(h)) if h[j] > -0.09]
    odd = sorted([j for j in found if abs(h[j] - here) > RISE], key=lambda j: -abs(h[j] - here))
    level = [j for j in found if abs(h[j] - here) <= RISE]
    picks = odd[: (n - 2) // 2] + level[: n - 2 - min(len(odd), (n - 2) // 2)]
    goals = [np.array([*xy[j], h[j]]) for j in picks]
    for j in range(len(xy) - 2, len(xy)):                           # and up in the air
        goals.append(np.array([xy[j, 0], xy[j, 1], max(h[j], here) + rng.uniform(0.08, 0.2)]))
    return goals


def _play_goals(pool, i, k, g, memory, gut, task, rng):
    """Free object k: each verb tried toward each of play's own goals, from the scene as it was. Returns the steps."""
    u = pool.envs[i].unwrapped; saved = _save(u); p = _pos(u, k); steps = 0
    for goal in own_goals(pool, i, k, rng):
        rel, _ = goal_relations(pool, i, k, goal); gk = with_goal(g, k, rel)
        D = goal - p; w = way(D / max(np.linalg.norm(D), 1e-9), p, pool.body); d0 = float(np.linalg.norm(D))
        via = None
        for verb, sentence in VERBS.items():
            if verb == "carry_around":
                continue                                             # going around is an impasse response
            _restore(u, saved)
            _, n, _ = _act_in_place(pool, i, k, sentence, goal, GOAL_STEPS, rests=RESTS & set(rel) != set(), via=via)
            steps += n
            dist = float(np.linalg.norm(goal - _pos(u, k))); got = dist < REACHED
            v = 1.0 if got else 0.5 * float(np.clip(1 - dist / max(d0, 1e-9), 0, 1))
            st = MS.Story(gk, roles={"target": k}, sentence=sentence, valence=v, source=f"{task} world {i} (play)")
            st.info = dict(way=w, verb=verb, goal=goal, reached=got)
            memory.write(st); gut.write(felt(gk, k, w, verb), 1.0 if got else -1.0)
    _restore(u, saved)
    return steps


def play(pool, worlds, memory=None, gut=None, task=None, log=None, seed=0):
    """Reward-free play in the given worlds of a pool (see the module's docstring). Returns the memory, the gut, and the
    steps play took."""
    memory = memory if memory is not None else MS.StoryMemory()
    gut = gut if gut is not None else Gut(bandwidth=0.5)
    task = task or pool.task; steps = 0; rng = np.random.default_rng(seed)
    for i in worlds:
        u = pool.envs[i].unwrapped; g = probe_world(pool, i)
        for k in range(g.n):
            if g.has("free", k) and _free(pool, i, k) is not None:  # a free thing: goals of its own
                steps += _play_goals(pool, i, k, g, memory, gut, task, rng)
                continue
            for verb, sentence in VERBS.items():                     # a constrained thing: its axis, both ways
                if verb == "carry_around":
                    continue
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


def _seen_fmap(seen):
    """What MU saw from above as a felt map (mw_felt.FeltMap): the height at every spot, so the goal's relations are
    read as touch reads them (mw_felt.felt_goal_relations)."""
    from step1.external.mw_felt import FeltMap
    f = FeltMap(); X, Y = np.meshgrid(seen.xs, seen.ys, indexing="ij")
    f.P = np.stack([X.ravel(), Y.ravel()], 1); f.H = seen.H.ravel().astype(float).copy()
    return f


def _try_real(pool, k, sentence, goal, steps, theta=None, F=None, rests=False):
    """One try for real, from the benchmark's reset, every step counted (honest play). Returns the thing's
    displacement, the steps, its first motion (mw_probe.FIRST), and the executor."""
    from step1.external.mw_probe import FIRST
    u = pool.envs[0].unwrapped; p0 = _pos(u, k); first = None; n = 0
    ex = Executor(sentence, {"target": k}, rests=rests, theta=theta, frame=F); O, S = pool._last[0]
    while n < steps and not (ex.done[0] or ex.stuck[0]):
        Og = O.copy(); Og[0, MO.GOAL] = goal
        A = ex.act(MO.objects(Og, S, n_obj=pool.layout.n_obj), S)
        O, R, d, info, S = pool.step_one(0, A[0]); n += 1
        dd = _pos(u, k) - p0
        if first is None and np.linalg.norm(dd) > FIRST:
            first = dd.copy()
        if d:
            break
    dd = _pos(u, k) - p0
    return dd, n, (dd if first is None else first), ex


def play_honest(pool, seed, memory, gut, motor, task, rng, log=None):
    """Reward-free play in one scene with nothing from the simulator's insides (OBS 5.190). Every try starts from the
    benchmark's reset and every step is counted. Returns the scene's structure and the steps.
    1. MU looks (mw_see: the depth view from above).
    2. It pokes each thing each way (8 around, and down), and tries to lift it: what moved, which ways, whether it
       rose (mw_probe's rules read the structure).
    3. It tries its verbs on each thing: a free thing toward places it sees (the most unusual surfaces, places in the
       air), a constrained thing along its axis, both ways. The goal's relations are read from what it saw.
    With learned motor skills (`motor`), every try's way is babbled (mw_motor) and felt; else the verbs as designed."""
    from step1.external.mw_see import SeenMap, seen_goals
    from step1.external.mw_felt import felt_goal_relations
    from step1.external.mw_probe import PUSH, _read_structure
    from step1.external.mu_probe import SceneGraph
    from step1.external.mw_motor import frame, situation, motor_value, grasp_top
    n_obj = pool.layout.n_obj; u = pool.envs[0].unwrapped; steps = 0
    pool.reset([seed]); P = np.stack([_pos(u, j) for j in range(n_obj)]) if n_obj else np.zeros((0, 3))
    seen = SeenMap.look(pool, 0, things=P); fmap = _seen_fmap(seen); g = SceneGraph(n_obj); blank = SceneGraph(n_obj)
    D = [np.array([math.cos(2 * math.pi * j / 8), math.sin(2 * math.pi * j / 8), 0.0]) for j in range(8)] + \
        [np.array([0.0, 0.0, -1.0])]
    learned = motor is not None

    def go(k, verb, sentence, target, steps_, g_, w_, rests=False, fresh=True, innate=False):
        nonlocal steps
        pool.reset([seed]); F = frame(P[k], pool.body)
        x = situation([float(g_.has(q, k)) for q in KINDS], w_, verb, seen, k, pool.body)
        th = motor.babble(x, verb, rng, hi=grasp_top(seen, k)) if learned and not innate else None
        v, n, f, ex = _try_real(pool, k, sentence, target, steps_, th, F, rests); steps += n
        return v, f, ex, x, th
    for k in range(n_obj):                                            # 2. what each thing is
        disp, first, rise = [], [], 0.0
        for d in D:
            v, f, ex, x, th = go(k, "press", VERBS["press"], P[k] + d * PUSH, POKE, blank, way(d, P[k], pool.body),
                                 innate=POKE_INNATE)
            disp.append(v); first.append(f)
            if learned and th is not None:
                motor.feel(x, "press", th, motor_value("press", ex, v, d))
        if any(np.linalg.norm(v) > 0.3 * PUSH for v in disp):
            for t in range(LIFT_TRIES if learned else 1):
                up = np.array([0.0, 0.0, 1.0])
                v, f, ex, x, th = go(k, "carry", [("grasp", "target"), ("lift", "target")], P[k] + up * 0.1, 150,
                                     blank, way(up, P[k], pool.body))
                rise = max(rise, float(v[2]))
                if learned:
                    motor.feel(x, "carry", th, motor_value("carry", ex, v, up, v[2] / 0.04))
                if rise > 0.03:
                    break
        _read_structure(g, k, disp, first, rise)
        for r in range(POKE_REPEATS):                                 # (poked again: experience for the models)
            for d in D:
                v, f, ex, x, th = go(k, "press", VERBS["press"], P[k] + d * PUSH, POKE, blank,
                                     way(d, P[k], pool.body), innate=POKE_INNATE)
                if learned and th is not None:
                    motor.feel(x, "press", th, motor_value("press", ex, v, d))
    for k in range(n_obj):                                            # 3. the verbs, on each thing
        if g.has("free", k):
            half = np.array([0.02, 0.02, max(P[k][2] - seen.under(P[k]), 0.01)])
            for goal in seen_goals(seen, k, rng, n=GOALS):
                rel, _ = felt_goal_relations(fmap, P[k], half, goal); gk = with_goal(g, k, rel)
                Dg = goal - P[k]; w = way(Dg / max(np.linalg.norm(Dg), 1e-9), P[k], pool.body)
                d0 = float(np.linalg.norm(Dg))
                for verb, sentence in VERBS.items():
                    if verb == "carry_around":
                        continue
                    for t in range(PLAY_TRIALS):
                        v, f, ex, x, th = go(k, verb, sentence, goal, GOAL_STEPS, gk, w, rests=RESTS & set(rel) != set())
                        dist = float(np.linalg.norm(goal - (P[k] + v))); got = dist < REACHED
                        val = 1.0 if got else 0.5 * float(np.clip(1 - dist / max(d0, 1e-9), 0, 1))
                        st = MS.Story(gk, roles={"target": k}, sentence=sentence, valence=val,
                                      source=f"{task} (play, honest)")
                        st.info = dict(way=w, verb=verb, goal=goal, reached=got, theta=th)
                        memory.write(st); gut.write(felt(gk, k, w, verb), 1.0 if got else -1.0)
                        if learned:
                            motor.feel(x, verb, th, motor_value(verb, ex, v, Dg / max(d0, 1e-9),
                                                                1 - dist / max(d0, 1e-9)))
        elif g.has("constrained", k):
            ax = np.asarray(g.axis[k], float)
            for d in (ax, -ax):
                w = way(d, P[k], pool.body)
                for verb, sentence in VERBS.items():
                    if verb == "carry_around":
                        continue
                    for t in range(PLAY_TRIALS):
                        moved, f, ex, x, th = go(k, verb, sentence, P[k] + d * TRY, TRY_STEPS, g, w)
                        val = float(np.clip(moved @ d / DONE, -1, 1))
                        st = MS.Story(g, roles={"target": k}, sentence=sentence, valence=val,
                                      source=f"{task} (play, honest)")
                        st.info = dict(way=w, verb=verb, moved=moved, theta=th)
                        memory.write(st); gut.write(felt(g, k, w, verb), 2 * max(val, 0.0) - 1)
                        if learned:
                            motor.feel(x, verb, th, motor_value(verb, ex, moved, d, val))
    if log:
        log(f"played in {task} (honest): " + "; ".join(g.describe()) + f"; {steps} steps")
    return g, steps


def grow(tasks, seed=1000, memory=None, gut=None, log=None, recorder=None, motor=None, honest=None):
    """Reward-free play in one scene of each task, a scene MU is never tested in (`seed`). Returns the memory, the gut
    and the steps play took. recorder: an mw_record.Record that writes every step down."""
    from step1.external.mw_pool import MWPool
    steps = 0; honest = HONEST_PLAY if honest is None else honest
    memory = memory if memory is not None else MS.StoryMemory()
    gut = gut if gut is not None else Gut(bandwidth=0.5)
    for j, task in enumerate(tasks):
        pool = MWPool(1, task, seed=seed); pool.recorder = recorder[task] if isinstance(recorder, dict) else recorder
        pool.reset([seed])
        if honest:
            _, n = play_honest(pool, seed, memory, gut, motor, task, np.random.default_rng(seed + j), log=log)
        else:
            memory, gut, n = play(pool, [0], memory, gut, log=log, seed=seed + j)
        steps += n; pool.close()
    return memory, gut, steps


def practice(mind, tasks, seed=2000, episodes=10, log=None, recorder=None, parent=None, naming=False):
    """MU practises tasks with the goal hidden and the reward felt, as the ML benchmarks' meta-training tasks are used:
    counted experience, one task drawn for each. Its memory and gut grow, and it learns what doing a task well feels
    like (the best reward it felt in the better part of its practice: `felt_success`). Searching wider when a task
    felt short of that (`aspiration`) did not help on the development split (OBS 5.165), so it is not switched on here.
    naming: the parent is there to say "done!" when a task is done (Meta-World's success, in practice only), and MU
    learns what that feels like (mw_done). Returns the steps."""
    from step1.external.mw_feel import Feel
    from step1.external.mw_pool import MWPool
    best, steps = [], 0
    if naming and mind.done is None:
        from step1.external.mw_done import Done
        mind.done = Done()
    mind.naming = naming
    for j, task in enumerate(tasks):
        pool = MWPool(1, task, seed=seed + j, goal_hidden=True); pool.reset([seed + j])
        pool.recorder = recorder[task] if isinstance(recorder, dict) else recorder
        pool.hold_task(); feel = None; mind.gut_mark = len(mind.gut.v)   # what is felt from here on is first hand
        if parent is not None and POINT:                     # a parent who knows what it wants shows where
            told = pool.envs[0].unwrapped._target_pos.copy()
        for e in range(episodes):
            O, _ = pool.reset([seed + j]); feel = feel or Feel(pool.layout.n_obj); n0 = len(feel.R)
            out = mind.live(pool, 0, feel, O[0], felt_reward=True); steps += out["steps"]
            if parent is not None:                           # it did not feel like success: the child calls
                ep_best = max(feel.R[n0:]) if len(feel.R) > n0 else -np.inf   # (mw_parent: show, then refer)
                if mind.felt_success is None or ep_best < WON * mind.felt_success:
                    parent.answer(mind, task, out)
                    if POINT:                                # ... and points: "there" (what goes there is the
                        feel.told = told                     # child's to find)
        best.append(max(feel.R))
        ex = own_explanation(mind, feel, pool, task)                  # where the goal stood, as MU understood it
        if ex is not None:
            mind.own_explanations.append(ex)
        pool.close()
        if naming:
            mind.done.settle()                               # what the parent named becomes felt
        mind.felt_success = float(np.percentile(best, 75))   # its growing sense of what success feels like
        if log:
            log(f"practised {task}: best felt {best[-1]:.2f}")
    mind.felt_success = float(np.percentile(best, 75))   # kept; widening the search on it is off (OBS 5.165)
    mind.naming = False                                  # the parent is not there at test time
    return steps


def own_explanation(mind, feel, pool, task):
    """Where the goal stood against what MU saw, as MU itself understood it in practice: the cause insight confirmed
    (a thing at its place, or the place a try aimed at), with no one pointing (mw_relate.Explanation). None when
    nothing was understood."""
    ins = getattr(feel, "insight", None); key = getattr(feel, "key0", None)
    if ins is None or ins.confirmed is None or key not in mind.seen:
        return None
    kind, k = ins.confirmed
    if kind == "thing":
        who, where = k, ins.snap["things"][k]
    elif kind == "try" and isinstance(ins.snap["try_"]["who"], (int, np.integer)):
        who, where = ins.snap["try_"]["who"], ins.snap["try_"]["goal"]
    else:
        return None
    from step1.external.mw_relate import Scene, Explanation
    return Explanation.of(Scene.read(mind.seen[key], int(who), body=pool.body), np.asarray(where, float),
                          source=f"{task} (own)")


def believe_experiment(feel, jf, felt_success, felt):
    """The end of an episode of a schema's experiment (SCHEMA). Its felt moments, kept apart while it ran (jf: the
    jump's frame, its buffer and peak), are believed, fed to goals from feel in order as if felt then, only if its best
    took the reward beyond the best felt before it by the jump's KEEP (mw_jump.value_of), or it felt like success
    (felt). Else they are let go, and what MU believes of the goal is as before: an analogy proposes, experience
    disposes, and a wrong analogy leaves no trace in the votes. Returns whether they were believed."""
    from step1.external import mw_jump as MJ
    before = max(feel.R) if feel.R else -np.inf
    if not jf["buffer"] or MJ.value_of(jf["peak"], before, felt_success, felt) <= MJ.KEEP:
        return False
    for m in jf["buffer"]:
        feel.sense(*m)
    if jf.get("won_at") is not None:                     # (where it felt like success, and the try then)
        feel.won_at = jf["won_at"]
    if jf.get("won_try") is not None:
        feel.won_try = jf["won_try"]
    return True


def merge(minds):
    """One mind from lives lived apart, in parallel (collect_mw groups): their stories and felt instances together.
    minds: [(memory, gut, ...)]."""
    memory, gut = MS.StoryMemory(), Gut(bandwidth=0.5)
    for mem, g, *_ in minds:
        memory.stories += mem.stories; gut.X += g.X; gut.v += g.v; gut.w += g.w
    return memory, gut


class MWMind:
    def __init__(self, memory, gut=None, purpose_w=0.35, good=0.3, gut_w=0.5, aspiration=None, valence="progress",
                 felt_success=None):
        self.memory = memory; self.gut = gut if gut is not None else Gut(bandwidth=0.5)
        self.purpose_w, self.good, self.gut_w = purpose_w, good, gut_w
        self.aspiration = aspiration        # widen the search when a task feels short of this (off: OBS 5.165)
        self.felt_success = felt_success    # what doing a task well has felt like (learned in practice), or None
        self.valence = valence              # how a try with the reward felt is judged: "progress" toward the aim,
                                            # "felt": the best reward it brought, against what success feels like, or
                                            # "success": progress, but a try that felt like success succeeded
        self.models = None                  # (world, hand): MU's learned models (mw_imagine); None: the simulator
        self.real_probes = 0; self.real_steps = 0   # experiments made for real because imagination was unsure
        self.scenes = {}                    # what each scene's things do, once found: remembered, not re-tested
        self.manners = {}                   # how each scene's things have gone, pressed from each side: (felt, weight)
        self.gut_mark = len(self.gut.v)     # the gut's instances from here on were felt first hand, in this task
        self.fmaps = {}                     # each scene's solids, as felt by touch (END "felt")
        self.probing = {}                   # experiments under way for real, by scene (REAL_EXPERIMENT "honest")
        self.debt = 0                       # steps of real experiments not yet paid from an episode's budget
        self.done = None                    # what "done" feels like, named by the parent in practice (mw_done)
        self.goal_places = None             # what places are for, from the parent's pointing in practice (mw_see)
        self.jumps = None                   # the felt memory of MU's own jumps (mw_jump), kept for life
        self.explanations = []              # where goals stood against what MU saw (mw_relate), shown by the parent
        self.own_explanations = []          # ... and as MU itself understood them in practice (insight), no parent
        self.schemas = None                 # what explanations of different tasks share (mw_relate.induce), induced
                                            # when first needed: (from how many explanations, the schemas)
        self.seen = {}                      # what MU has seen of each scene (mw_see.SeenMap), by scene
        self.grasp_tally = {}               # (scene, thing) -> [grasps tried, held, widened] (MU_GRASP_SEEN_AFTER)
        self.naming = False                 # practising now with the parent there to say "done!"
        self.motor = None                   # how MU does its verbs, learned in play (mw_motor), with MOTOR "learned"
        self.now = {}                       # the scene MU is acting in: what it saw, where its body is (mw_motor)
        self.rng = np.random.default_rng(0)
        self.trace = None                   # a list to record every try into (analysis, figures), or None

    def see(self, pool, i):
        """The scene's structure: remembered if MU has met this scene before (the same things in the same places);
        else imagined in its learned models when it has them and they agree; else found by experiments in the scene
        itself, whose steps are paid from the coming episodes' budgets (debt; counted: real_probes, real_steps).
        Without models, the simulator stands in for imagination (mw_probe), and nothing is owed."""
        u = pool.envs[i].unwrapped
        key = tuple(np.round(np.asarray(u._get_pos_objects())[:3 * pool.layout.n_obj], 2))   # (not the task's name)
        if key in self.scenes:
            return self.scenes[key]
        if self.models is None and STRUCTURE == "act":       # felt while acting, without models: free to begin
            from step1.external.mu_probe import SceneGraph    # with, and liftable until found otherwise
            g = SceneGraph(pool.layout.n_obj)
            for k_ in range(g.n):
                g.rel[("free", k_)] = 1.0; g.rel[("liftable", k_)] = 1.0
            self.scenes[key] = g
            return g
        if self.models is None and HONEST_PRACTICE:          # honest, without models: experiment for real, in the
            from step1.external.mw_probe import ProbeReal     # episodes' own steps, knowing nothing meanwhile
            from step1.external.mu_probe import SceneGraph
            blank = SceneGraph(pool.layout.n_obj)
            self.probing.setdefault(key, ProbeReal(pool.layout.n_obj, doubt="all", base=blank, how=self._how(pool)))
            return blank
        if self.models is None:
            g = probe_world(pool, i)
        else:
            from step1.external import mw_imagine as MI
            O, S = pool._last[i]; ob = MO.objects(O, S, n_obj=pool.layout.n_obj)
            g, sure, _, doubt = MI.probe_learned(*self.models, ob["movable"][0], ob["tips"][0], detail=True)
            if STRUCTURE == "act":                           # felt while acting: the models' strong agreement, else
                g = g if sure else MI.free_unless_sure(MI.probe_learned.votes, pool.layout.n_obj)   # free; no
                self.scenes[key] = g                         # experiments (_feel_structure re-reads it)
                return g
            if not sure and UNSURE == "free":                # unsure: free unless the members strongly agree
                g = MI.free_unless_sure(MI.probe_learned.votes, pool.layout.n_obj); sure = True
            if not sure and REAL_EXPERIMENT == "honest":     # unsure: experiment for real, in the episodes'
                from step1.external.mw_probe import ProbeReal    # own steps (live runs it), imagined meanwhile:
                self.probing.setdefault(key, ProbeReal(pool.layout.n_obj, doubt=doubt if TARGETED == "doubt" else
                                                       "all" if TARGETED == "all" else None, base=g,
                                                       how=self._how(pool)))
                return g
            if not sure and REAL_EXPERIMENT == "1":          # unsure: try it for real, and pay for it
                g = probe_world(pool, i); self.real_probes += 1; self.real_steps += g.steps; self.debt += g.steps
        self.scenes[key] = g
        return g

    def _feel_structure(self, key, path):
        """What each thing is, felt from how it moved in the episode (STRUCTURE "act"): its bouts of motion (BOUT in
        one go). BOUTS or more, all along one line (ALIGN): constrained, along it. Bouts in different directions:
        free. Fewer: as believed. What lifting showed is kept (a thing that rose is liftable)."""
        g = self.scenes.get(key)
        if g is None:
            return
        import copy as _copy
        g2 = _copy.deepcopy(g); P = path[::5]
        for k in range(g.n):
            x = P[:, k]; bouts, a = [], 0
            for t in range(1, len(x)):                           # a bout: moving steps in a row
                if np.linalg.norm(x[t] - x[t - 1]) < 0.002:
                    if np.linalg.norm(x[t - 1] - x[a]) > BOUT:
                        bouts.append(x[t - 1] - x[a])
                    a = t
            if np.linalg.norm(x[-1] - x[a]) > BOUT:
                bouts.append(x[-1] - x[a])
            if any(b[2] > BOUT for b in bouts):                  # it rose: liftable
                g2.rel.pop(("unliftable", k), None); g2.rel[("liftable", k)] = 1.0
            if len(bouts) < BOUTS:
                continue
            v = np.stack([b / np.linalg.norm(b) for b in bouts]); w, U = np.linalg.eigh(v.T @ v / len(v))
            ax = U[:, -1] * np.sign(U[np.argmax(np.abs(U[:, -1])), -1])
            for r in ("free", "constrained", "fixed"):
                g2.rel.pop((r, k), None)
            if all(abs(float(b_ @ ax)) >= ALIGN for b_ in v):
                g2.rel[("constrained", k)] = 1.0; g2.axis[k] = ax
            else:
                g2.rel[("free", k)] = 1.0
                if hasattr(g2.axis, "pop"):
                    g2.axis.pop(k, None)
        self.scenes[key] = g2

    def _how(self, pool):
        """For experiments done for real (mw_probe.ProbeReal): how to press or grasp, with learned motor skills (None:
        as designed). The thing's kind is not known yet."""
        if MOTOR == "designed":
            return None
        from step1.external.mu_probe import SceneGraph
        from step1.external.mw_motor import frame as _mframe

        def how(k, verb, d, p):
            if verb == "press" and POKE_INNATE:                      # an experiment's poke is innate
                return None, None
            th = self.way_to(SceneGraph(pool.layout.n_obj), k, way(d, p, pool.body), verb)
            return th, _mframe(p, pool.body)
        return how

    def press_side(self, key, d, tried):
        """The side to press a thing from, a motor schema's parameter learned by trial and error on this thing (key:
        its scene and index): behind (away from where it must go) first, then the most behind-like sides. A side's
        worth is what pressing from it has felt like here, an untried side counting as its PRIOR: behind's, and for
        another side what behind has been felt to be worth (within +-PRIOR) less PRIOR times how far it stands from
        behind. So MU presses from behind until that has failed on this thing, tries the next side when it fails, and
        keeps to a side that worked. The side is the thing's own (a door's handle, a dial's knob), so nothing about it
        is carried to other things. Returns the side and whether it is behind."""
        opts = [-d] + sorted((s_ for s_ in SIDES if float(s_ @ -d) < 0.9), key=lambda s_: float(s_ @ d))
        rec = self.manners.get(key, [])
        felt_ = np.zeros(len(opts)); mass = np.zeros(len(opts))
        for side, v, wt in rec:                                     # each past press of this thing, to its side
            j_ = int(np.argmax([float(side @ o) for o in opts]))
            if float(side @ opts[j_]) > 0.9:
                felt_[j_] += wt * v; mass[j_] += wt
        behind = (felt_[0] + PRIOR_MASS * PRIOR) / (mass[0] + PRIOR_MASS)
        prior = np.array([PRIOR] + [float(np.clip(behind, -PRIOR, PRIOR)) - PRIOR * (1 + float(s_ @ d))
                                    for s_ in opts[1:]])
        worth = (felt_ + PRIOR_MASS * prior) / (mass + PRIOR_MASS)
        free = [j_ for j_, s_ in enumerate(opts) if all(float(s_ @ t_) < 0.9 for t_ in tried)] or list(range(len(opts)))
        j = max(free, key=lambda j_: (round(float(worth[j_]), 6), -j_))
        return opts[j], j == 0

    def _gut_part(self, x, start, stop):
        """The gut's value at felt situation x from its instances [start:stop] only, and its confidence (mass, at most
        1)."""
        X, v, wt = self.gut.X[start:stop], self.gut.v[start:stop], self.gut.w[start:stop]
        if not v:
            return 0.0, 0.0
        k = np.asarray(wt) * np.exp(-((np.stack(X) - x[None]) ** 2).sum(-1) / (2 * self.gut.bw ** 2))
        m = float(k.sum())
        return (float((k * np.asarray(v)).sum() / m) if m > 1e-12 else 0.0), min(1.0, m)

    def candidates(self, g, k, w, fresh=True):
        """One sentence per verb, best first. A verb's sentence comes from the story that best maps onto object k by
        structure, weighed by how well it went and by purpose (its way against the goal's way w); the gut's feeling
        about the verb here is added."""
        best, per = {}, {}
        for st in self.memory.stories:
            if st.valence < self.good or "verb" not in st.info:
                continue
            if "analogy" in LESION:                      # no structure mapping: every story counts alike
                fit = 1.0
            else:
                m = MS.map_story(st, g, target=k)
                fit = m.score / max(MS.map_story(st, st.graph, target=st.roles["target"]).score, 1e-9)
            if fit < 0.5:
                continue
            purpose = math.exp(-float(((st.info["way"] - w) ** 2).sum()) / (2 * self.purpose_w ** 2))
            sc, verb = fit * st.valence * purpose, st.info["verb"]
            if verb not in best or sc > best[verb][0]:
                best[verb] = (sc, st)
            if MOTOR != "designed":                      # the ways the best recalled stories were done
                per.setdefault(verb, []).append((sc, st.info.get("theta")))
        if not best:                                     # an impasse: no story maps. Every verb, on its record in
            for verb, sentence in VERBS.items():         # play alone, and the gut decides (math/19 §2.4 step 6)
                vals = [st.valence for st in self.memory.stories if st.info.get("verb") == verb] or [0.0]
                st = MS.Story(g, roles={"target": k}, sentence=sentence, valence=float(np.mean(vals)), source="impasse")
                st.info = dict(way=w, verb=verb); best[verb] = (0.1 * st.valence, st)
        if MOTOR != "designed" and k is not None:       # how to do each verb here (mw_motor): the gut chooses
            for verb, (sc, st) in list(best.items()):
                if verb not in ("press", "carry", "carry_over"):
                    continue
                rem = [th for _, th in sorted(per.get(verb, []), key=lambda r: -r[0])[:3]]
                th = self.way_to(g, k, w, verb, fresh, rem)
                st2 = MS.Story(st.graph, roles=dict(st.roles), sentence=list(st.sentence), valence=st.valence,
                               source=st.source)
                st2.info = dict(st.info, theta=th); best[verb] = (sc, st2)
        out = []
        for verb, (sc, st) in best.items():
            x = felt(g, k, w, verb, fresh)
            if "gut" in LESION:                          # emotion lesioned: no felt value of an approach (no somatic
                out.append((sc, st)); continue           # marker, no remembered frustration); all else the same
            if GUT_LOCAL:                                # first hand, here: frustration is strong; felt elsewhere
                v_h, n_h = self._gut_part(x, self.gut_mark, None)   # (other tasks, play, the parent): a gentle prior
                v_p, n_p = self._gut_part(x, 0, self.gut_mark)      # that orders what to try, never forbids it
                out.append((sc + (MARK * v_h * n_h if v_h < 0 else self.gut_w * v_h * n_h) + self.gut_w * v_p * n_p, st))
                continue
            v, mass, _ = self.gut.value(x[None])
            v, near = float(v[0]), float(min(1.0, mass[0]))
            out.append((sc + (MARK * v * near if v < 0 else self.gut_w * v * near), st))
        return sorted(out, key=lambda x: -x[0])

    def motor_x(self, g, k, w, verb, fresh=True):
        """A try's felt situation for the motor gut (mw_motor.situation): the story's felt vector and the thing as seen."""
        from step1.external.mw_motor import situation
        return situation([float(g.has(q, k)) for q in KINDS], w, verb, self.now.get("seen"), k,
                         self.now.get("body", np.zeros(3)))

    def way_to(self, g, k, w, verb, fresh=True, remembered=()):
        """How to do `verb` on thing k now (mw_motor): a new way each time (MOTOR "random"), else the one the gut feels
        best among the remembered ways and new ones (lesioned: the best recalled story's way)."""
        from step1.external.mw_motor import Motor, grasp_top
        if self.motor is None:
            self.motor = Motor()
        hi = grasp_top(self.now.get("seen"), k)                       # (MU_GRASP_SEEN: as high as its top,
        if hi is not None:                                             # MU_GRASP_SEEN_AFTER: once holding low
            from step1.external.mw_motor import widen_now                # has failed on it in this task)
            tally = getattr(self, "grasp_tally", {}).setdefault((self.now.get("scene"), k), [0, 0, False])
            tally[2] = widen_now(tally)
            hi = hi if tally[2] else None
        if MOTOR == "random":
            return Motor.sample(verb, self.rng, hi=hi)
        return self.motor.choose(self.motor_x(g, k, w, verb, fresh), verb, self.rng, remembered=remembered,
                                 lesion="gut" in LESION, hi=hi)

    def attempt(self, pool, i, O=None, budget=500, watch=None):
        """One episode of the task in world i, from its reset, as the benchmark sets it (see the module's docstring),
        with the goal visible. O: the reset's observation of world i (1, 39). Success is Meta-World's own, at any step.
        `watch(u, what)`, if given, sees every real step, with what MU is doing (figures)."""
        u = pool.envs[i].unwrapped
        O = pool._hide(np.asarray(u._get_obs(), np.float64)[None].copy()) if O is None else \
            np.asarray(O, np.float64).reshape(1, -1).copy()
        goal = O[0, MO.GOAL].copy(); g = self.see(pool, i); P = np.stack([_pos(u, j) for j in range(g.n)])
        movable = [j for j in range(g.n) if not g.has("fixed", j)] or list(range(g.n))
        k = min(movable, key=lambda j: np.linalg.norm(P[j] - goal))           # what the goal is about (see above)
        pay = min(self.debt, budget); self.debt -= pay; budget -= pay   # real experiments are paid for in steps
        scene_key = tuple(np.round(P.ravel(), 2))                       # (things where they were at the start)
        if END == "felt":                                                # what MU has felt of the scene's solids
            from step1.external.mw_felt import touch, places_to_touch
            fmap = self.fmaps.setdefault(scene_key, _new_fmap())
            for j in range(g.n):                                         # a thing at rest rests on something
                fmap.add(P[j][:2], P[j][2] - (0.02 if P[j][2] > 0.02 else P[j][2]))
            if budget > TOUCH_SPARE and \
                    (not len(fmap) or np.min(np.linalg.norm(fmap.P - goal[None, :2], axis=1)) > TOUCH_NEAR):
                used = touch(pool, i, fmap, places_to_touch(P[k], goal, n_way=TOUCH_WAY),
                             budget=min(TOUCH_VISIBLE, budget - TOUCH_SPARE))  # one episode, all of it counted:
                budget -= used                                           # touch only a little
                O = pool._last[i][0].copy()
        return self._episode(pool, i, O, g, lambda done=False: (k, goal), None, budget, watch, stop=True,
                             scene=scene_key)

    def _schema_places(self, pool, key0, k, g):
        """Where the schemas put the goal of thing k in the scene as MU saw it before acting (mw_relate.schema_places;
        SCHEMA "lesion": as many places, at random in reach): none for a thing on a path (it keeps the jump's `end`),
        or where no schema binds. The schemas are induced from MU's explanations when first needed."""
        if not g.has("free", k) or key0 not in self.seen or not self.explanations:
            return []
        from step1.external.mw_relate import Scene, induce, schema_places
        if self.schemas is None or self.schemas[0] != len(self.explanations):
            self.schemas = (len(self.explanations), induce(self.explanations))
        sc = Scene.read(self.seen[key0], k, body=pool.body)
        return [p_ for p_, _, _ in schema_places(sc, self.schemas[1], lesion=SCHEMA == "lesion", key=key0)]

    def _jump(self, pool, i, feel, g, P, movable, key0, tries_for, ins):
        """At the start of an adaptation episode: is MU stuck, and if so, which re-description acts now (mw_jump)?
        Returns the frame acting in this episode (dict: frame, who, targets, j, x) or None. A schema's experiment
        (SCHEMA) is in quarantine (sandbox): its moments are kept apart (buffer, peak) until _live judges them."""
        from step1.external import mw_jump as MJ
        if self.jumps is None:
            self.jumps = MJ.Jumps()
        if getattr(feel, "impasse", None) is None:
            feel.impasse = MJ.Impasse()
        imp = feel.impasse; fs = self.felt_success
        met = bool(fs and feel.R and max(feel.R) >= WON * fs) or (ins is not None and ins.snap is not None)
        if getattr(feel, "maybe_done", False):                           # it may be done already: the impasse
            met = True                                                   # may be false; do not jump
        if met or (ins is not None and (ins.testing or ins.confirmed is not None)):
            imp.frame = None; return None                                # insight's turn, or nothing to solve
        if imp.frame is None and not imp.stuck(met):
            return None
        got = feel.guess()
        k = got[0] if got is not None and got[0] != "hand" else movable[0]
        x = MJ.situation(g.has("constrained", k), g.has("free", k), g.n > 1, imp.best, fs, imp.episodes)
        if imp.frame is None:                                            # stuck: step outside the framing
            places = self._schema_places(pool, key0, k, g) if SCHEMA != "0" else []   # (SCHEMA: does one bind here?)
            can = bool(places) if SCHEMA != "0" else bool(self.explanations and key0 in self.seen)
            app = {"doubt", "continue"} | ({"analogy"} if can else set()) | \
                ({"end"} if g.has("constrained", k) else set()) | \
                ({"up", "onto"} if g.has("free", k) else set()) | ({"other"} if len(movable) > 1 else set())
            frame = "analogy" if places and "analogy" not in imp.tried else \
                self.jumps.choose(x, app, imp.tried)                     # (a schema that binds is tried first)
            if frame is None:
                return None
            if getattr(imp, "first", None) is None:                    # what it believed before it ever jumped
                imp.first = (feel.beliefs(), imp.best)
            imp.frame, imp.before, imp.x = frame, imp.expected(), x; imp.tried.append(frame)
            imp.log.append([imp.episodes, frame, None])
            if frame == "doubt":
                imp.kept = feel.beliefs(); feel.forget()                 # feel it out again from nothing
            if frame == "analogy" and places:                            # a schema's experiment: its places in turn,
                imp.schema = dict(who=k, places=places, j=0, episodes=0)  # each episode from where the last left off
        frame = imp.frame; targets = []
        sch = getattr(imp, "schema", None) if frame == "analogy" and SCHEMA != "0" else None
        k = sch["who"] if sch is not None else k                         # (the thing it is about, all along)
        fits = {"end": g.has("constrained", k) and k in g.axis, "up": g.has("free", k), "onto": g.has("free", k),
                "other": len(movable) > 1}
        if sch is not None:
            fits["analogy"] = g.has("free", k)
        if not fits.get(frame, True):                                    # what the thing is was felt anew (STRUCTURE
            imp.frame = None; return None                                # "act"): the frame no longer applies
        if frame == "end":
            ax = np.asarray(g.axis[k], float); s = 1.0
            if got is not None and got[0] == k:
                s = 1.0 if float((np.asarray(got[1]) - P[k]) @ ax) >= 0 else -1.0
            s = s if imp.tried.count("end") % 2 == 1 else -s             # the other way, the second time
            targets = [P[k] + ax * s * MJ.REACH]
        elif frame == "up":
            base = np.asarray(got[1], float) if got is not None and got[0] == k else P[k]
            targets = [base + np.array([0, 0, MJ.UP]), base + np.array([0, 0, 2 * MJ.UP])]
        elif frame == "other":
            k = next((j for j in movable if j != k), k); targets = list(tries_for(k))
        elif frame == "onto" and key0 in self.seen:
            from step1.external.mw_see import structures
            targets = structures(self.seen[key0], k)
        elif frame == "analogy" and sch is not None:                     # a schema's experiment, in quarantine (_live)
            return dict(frame=frame, who=k, targets=[q.copy() for q in sch["places"]], j=sch["j"], sandbox=True,
                        buffer=[], peak=-np.inf, aims=0, won=False, won_at=None, won_try=None)
        elif frame == "analogy" and key0 in self.seen:                   # isomorphic thinking with relations
            from step1.external.mw_relate import Scene, analogies
            sc = Scene.read(self.seen[key0], k, body=pool.body)
            targets = [p_ for p_, _, _ in analogies(sc, self.explanations, n=4, lesion=RELATE_LESION,
                                                     rng=np.random.default_rng(i + imp.episodes))]
        return dict(frame=frame, who=k, targets=[np.asarray(t, float) for t in targets], j=0)

    def _regret(self, feel, ins):
        """Before evaluation: if MU jumped and no episode from the first jump on took the reward beyond the plateau
        (none was worth keeping) or met success, the jumps were experiments that failed: it goes back to what it believed
        before the first one (an impasse can be false: handle-pull-side had met success at a reward that does not feel
        like it, OBS 5.184)."""
        imp = feel.impasse
        if getattr(imp, "first", None) is None or getattr(imp, "regretted", False):
            return
        imp.regretted = True
        from step1.external import mw_jump as MJ
        helped = any(v is not None and v > MJ.KEEP for _, _, v in imp.log)   # a jump (or going on) that took the
        saved, _ = imp.first                                                  # reward beyond the plateau, or success
        if helped or (ins is not None and ins.confirmed is not None):
            return
        feel.believe(saved); imp.log.append([imp.episodes, "regret", None])

    def _jumped(self, feel, imp, jf, felt):
        """After an adaptation episode: progress felt, and, if a re-description acted, what it did (kept if it took the
        reward beyond what had been felt). A schema's experiment is judged on what it felt in quarantine, believed or
        not, and goes on while places remain, for at most SCHEMA_EPISODES."""
        from step1.external import mw_jump as MJ
        fs = self.felt_success; ep = feel.ep_best if np.isfinite(feel.ep_best) else -np.inf
        box = jf is not None and jf.get("sandbox", False)
        if box:
            ep = jf["peak"]
        met = bool(fs and feel.R and max(feel.R) >= WON * fs) or felt
        if imp.frame is not None and jf is not None:
            v = MJ.value_of(ep, imp.before, fs, felt)
            self.jumps.remember(imp.x, imp.frame, v)
            imp.log[-1][2] = v if not box or imp.log[-1][2] is None else max(imp.log[-1][2], v)   # (its best episode)
            if v <= MJ.KEEP and imp.frame == "doubt" and getattr(imp, "kept", None) is not None:
                feel.believe(imp.kept)                                   # regret: what it believed was better
            if box:                                                      # the experiment: on while places remain
                imp.schema["episodes"] += 1; imp.schema["j"] = jf["j"]
                if met or imp.schema["episodes"] >= SCHEMA_EPISODES or jf["j"] >= len(jf["targets"]):
                    imp.frame = None
            elif v <= MJ.KEEP or met:
                imp.frame = None                                         # it did not help: the next impasse
            else:                                                        # it helped: keep to it, and expect
                imp.before = max(imp.before, ep)                         # as much again
        imp.episode_end(ep, met, fs)

    def places_for(self, pool, i, key, P, k, feel=None):
        """Where free thing k could be put, from what MU sees of the scene (mw_see): the places that look most like
        where things go (when the parent has taught what places are for, PLACES "learned"), else spots of the reach,
        the most unusual surfaces first, and two in the air."""
        from step1.external.mw_see import seen_goals, LO, HI
        seen = self.seen[key]                                            # as MU saw the scene before acting
        first = []
        if RELATE_PRIOR in ("1", "2") and self.explanations:            # where the goals of scenes like this
            from step1.external.mw_relate import Scene, analogies         # one stood, mapped onto this one, first
            sc = Scene.read(seen, k, body=pool.body)
            first = [p_ for p_, _, _ in analogies(sc, self.explanations, n=4, lesion=RELATE_LESION,
                                                   rng=np.random.default_rng(i + k))
                     if LO[0] <= p_[0] <= HI[0] and LO[1] <= p_[1] <= HI[1]]
            if RELATE_PRIOR == "2" and feel is not None:                 # hypotheses already tried in this task
                done_ = getattr(feel, "relate_done", set())                 # are not proposed again
                first = [p_ for p_ in first if tuple(np.round(p_, 2)) not in done_]
                feel.relate_hyp = getattr(feel, "relate_hyp", set()) | {tuple(np.round(p_, 2)) for p_ in first}
        def apart(got):                                                  # taken in turn with the places seen
            got = [q for q in got if all(np.linalg.norm(q - f) > 0.06 for f in first)]   # (analogy is not always
            out = []                                                     # nearer: a hole's "up" is seen, OBS 5.189)
            for j in range(max(len(first), len(got))):
                out += first[j:j + 1] + got[j:j + 1]
            return out
        if PLACES == "learned" and self.goal_places is not None:
            got = self.goal_places.where(seen, seen.thing(k)[0], n=6)
            if got:
                return apart(got)
        return apart(seen_goals(seen, k, np.random.default_rng(i + k), n=6))

    def live(self, pool, i, feel, O=None, budget=500, felt_reward=True, watch=None):
        """One episode with the goal hidden (_live). With MU_REPEAT, every adaptation episode's motions are kept, and an
        evaluation episode first does again the one that felt best (mw_repeat)."""
        if not REPEAT or feel is None or getattr(feel, "repeat_off", False):
            return self._live(pool, i, feel, O, budget, felt_reward, watch)
        from step1.external.mw_repeat import Repeat
        if getattr(feel, "repeat", None) is None:
            feel.repeat = Repeat()
        rep = feel.repeat
        if felt_reward:
            with rep.recording(pool, i):
                return self._live(pool, i, feel, O, budget, felt_reward, watch)
        opt = rep.choose()
        if opt is not None and opt[0] == "repeat":
            out = rep.replay(pool, i, opt[1], budget, watch)
        else:
            out = self._live(pool, i, feel, O, budget, felt_reward, watch)
        if opt is not None:
            rep.done(out["success"])
        return out

    def _live(self, pool, i, feel, O=None, budget=500, felt_reward=True, watch=None):
        """One episode with the goal hidden, as the ML benchmarks set it (mw_feel). MU acts toward where it believes the
        goal is, and, while it feels the reward (the benchmark's adaptation episodes), updates that belief from every
        step and re-aims. Without the reward (evaluation episodes) it acts on what it believes. While a thing has not
        been moved, it might be what the goal is about, so MU moves each thing in turn (giving up on one it cannot
        move), the ways its structure allows: a constrained thing along its axis, both ways; a free thing toward places
        imagination says it could rest, and up."""
        u = pool.envs[i].unwrapped
        O = pool._hide(np.asarray(u._get_obs(), np.float64)[None].copy()) if O is None else \
            np.asarray(O, np.float64).reshape(1, -1).copy()
        g = self.see(pool, i); P = np.stack([_pos(u, j) for j in range(g.n)])
        key0 = tuple(np.round(P.ravel(), 2))
        if feel is not None:
            feel.key0 = key0                                             # (the scene, for what practice keeps)
            if felt_reward:
                feel.n_ep = getattr(feel, "n_ep", -1) + 1                # (adaptation episodes so far)
        if (PLACES != "sim" or MOTOR != "designed") and key0 not in self.seen:   # a new scene: look first
            from step1.external.mw_see import SeenMap                    # (mw_see: the depth view from above)
            self.seen[key0] = SeenMap.look(pool, i, things=P)
        self.now = dict(seen=self.seen.get(key0), body=pool.body, scene=key0)
        probed = key0 in self.probing and felt_reward            # (things moved before MU acts: no fair test)
        if key0 in self.probing and felt_reward:                 # experiments under way: go on with them first
            pr = self.probing[key0]
            feel_it = (lambda O_, R: feel.sense(O_[0, 0:3], np.stack([_pos(u, j) for j in range(g.n)]), R, O_[0, 3])) \
                if feel is not None and PROBE_FEEL else None
            budget -= pr.run(pool, i, budget - PROBE_SPARE, feel_it)
            O = pool._last[i][0].copy()
            if pr.done:
                g = self.scenes[key0] = pr.graph(); del self.probing[key0]
                self.real_probes += 1; self.real_steps += pr.used
            P = np.stack([_pos(u, j) for j in range(g.n)])           # where things are after the experiments
        movable = [j for j in range(g.n) if not g.has("fixed", j)] or list(range(g.n))
        if feel is not None:
            feel.know({j for j in range(g.n) if g.has("constrained", j)})
        cache = {}
        ins = None                                                       # a success to explain (mw_insight)
        if INSIGHT and feel is not None:
            if getattr(feel, "insight", None) is None:
                from step1.external.mw_insight import Insight
                feel.insight = Insight(g.n)
            ins = feel.insight
            ins.episode_start(felt_reward)
        start = [P]                                                      # where things were when the episode began

        def tries_for(k):                                                # the ways k's structure lets it move
            if k not in cache:
                if g.has("constrained", k):
                    ax = np.asarray(g.axis[k], float)
                    cache[k] = [P[k] + ax * 0.15, P[k] - ax * 0.15, P[k] + ax * 0.3, P[k] - ax * 0.3]
                elif g.has("free", k) and PLACES != "sim":                # where it could go, from what MU sees
                    cache[k] = self.places_for(pool, i, key0, P, k, feel)   # (mw_see: no simulator at test time)
                elif g.has("free", k) and _free(pool, i, k) is not None:  # (before OBS 5.181: imagined in a copy
                    cache[k] = own_goals(pool, i, k, np.random.default_rng(i + k), n=6)   # of the simulator)
                else:
                    cache[k] = [P[k] + np.array([0, 0, 0.1])]
            return cache[k]
        state = dict(j=0, last=None)
        search = dict(i=0, off=np.zeros(3))                              # the near-miss search, without the reward
        if SEARCH_KEEP and not felt_reward and feel is not None:         # ... carried across the evaluation
            if feel.search is None:                                      # episodes: after a failure it goes on
                feel.search = search                                     # from where it stopped, after a success
            search = feel.search                                         # it does the same again
        snapshot = dict(i=search["i"], off=search["off"].copy())

        def place(who_, g_):
            """Where to go for the goal: where the hand or the thing was when it last felt like success (REMEMBER), or
            the belief."""
            if REMEMBER == "place" and feel is not None and feel.won_at is not None:
                hand_w, things_w = feel.won_at
                return hand_w.copy() if who_ == "hand" else things_w[who_].copy()
            if REMEMBER == "try" and feel is not None and feel.won_try is not None and feel.won_try["who"] == who_:
                return feel.won_try["goal"].copy()                       # the aim it had when it felt like success
            return g_

        def near(who_):
            """Places near a belief to search, nearest first: along the path for a thing on one, else each way."""
            if who_ != "hand" and g.has("constrained", who_):
                ax = np.asarray(g.axis[who_], float)
                return [sg * ax * r for r in SEARCH + (0.09,) for sg in (1, -1)]
            if SEARCH_DOWN:                                              # down first: things are put down onto
                order = [(0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)]   # or into something
                return [np.array(v, float) * r for r in SEARCH for v in order]
            return [np.array(v, float) * r for r in SEARCH for v in AROUND]
        if feel is not None and ((not AROUND_FIX and not AROUND_KEEP) or
                                 (SATISFY and self.felt_success is not None and feel.R and
                                  max(feel.R) >= FELT_SUCCESS * self.felt_success)):
            feel.around = feel.cycled = 0                                # each episode anew (as before OBS 5.171)
            feel.pattern = None; feel.probe_r = {}

        def explore(k):
            tr = tries_for(k); tgt = tr[state["j"] % len(tr)]               # the next place to try
            hyp = RELATE_PRIOR == "2" and tuple(np.round(tgt, 2)) in getattr(feel, "relate_hyp", set())
            state["on"] = state.get("on", 0) + 1 if hyp else 0
            if np.linalg.norm(_pos(u, k) - tgt) < 0.03 or (hyp and state["on"] > HYP_GIVE_UP):
                if hyp:                                                  # an analogy's place, tried (reached, or
                    feel.relate_done = getattr(feel, "relate_done", set()) | {tuple(np.round(tgt, 2))}   # the thing would
                state["j"] += 1; state["on"] = 0; tgt = tr[state["j"] % len(tr)]               # not go): not again
            feel.explored[k] = feel.explored.get(k, 0) + REAIM
            return k, tgt

        def explained():
            """(who, where) from insight (mw_insight): the cause under test, or the one confirmed; else None."""
            return ins.target(np.stack([_pos(u, j) for j in range(g.n)])) if ins is not None else None

        jf = None                                                        # the MU jump (mw_jump): a re-description
        imp = None                                                       # acting in this episode, if stuck
        if JUMP and JUMP_REGRET and not felt_reward and feel is not None and getattr(feel, "impasse", None) is not None:
            self._regret(feel, ins)                                      # evaluation: undo jumps that did nothing
        if JUMP and felt_reward and feel is not None:
            jf = self._jump(pool, i, feel, g, P, movable, key0, tries_for, ins)
            imp = feel.impasse

        def jump_target():
            """The re-description's next place: like exploring, the next one when the thing is there. A schema's
            experiment also gives up on a place after SCHEMA_AIMS aims at it, and stays once it felt like success."""
            who_, tg = jf["who"], jf["targets"]
            now = O_now[0][0, 0:3] if who_ == "hand" else _pos(u, who_)
            if jf.get("sandbox"):
                jf["aims"] += 1
                if not jf["won"] and (np.linalg.norm(now - tg[jf["j"] % len(tg)]) < 0.03 or jf["aims"] > SCHEMA_AIMS):
                    jf["j"] += 1; jf["aims"] = 1
                return who_, tg[jf["j"] % len(tg)].copy()
            if np.linalg.norm(now - tg[jf["j"] % len(tg)]) < 0.03:
                jf["j"] += 1
            return who_, tg[jf["j"] % len(tg)].copy()

        def aim(done=False):
            got = explained()
            if got is not None:                                          # an experiment, or acting on what it
                return got[0], got[1] + (0 if felt_reward else search["off"])   # found: no feeling around
            if jf is not None and jf["targets"]:                         # stuck: acting on a re-description
                return jump_target()
            if felt_reward and feel is not None:                         # a thing not yet moved might be what the
                untried = [k for k in movable if feel.count[k] < MIN_VOTES and feel.explored.get(k, 0) < TRY_THING]
                if untried:                                              # goal is about: go and move it
                    return explore(untried[0])
            got = feel.guess() if feel is not None else None
            if got is None:
                return explore(movable[0])
            who, g_ = got
            if not felt_reward:                                          # no reward to feel: go where it believes
                return who, place(who, g_) + search["off"]               # (+ the near-miss search's offset)
            now = O_now[0][0, 0:3] if who == "hand" else _pos(u, who)    # feel around the belief, a little each way
            held = who == "hand" or np.linalg.norm(O_now[0][0, 0:3] - now) < HELD   # the hand is at the thing
            still = state.get("prev") is not None and np.linalg.norm(now - state["prev"]) < STILL_AIM
            unsatisfied = not SATISFY or self.felt_success is None or \
                (max(feel.R) if feel.R else -np.inf) < FELT_SUCCESS * self.felt_success
            fix = AROUND_FIX and unsatisfied
            arrived = state["last"] is not None and (np.linalg.norm(now - state["last"]) < 0.02 or
                                                     (fix and still and held) or   # there, or as near as it goes:
                                                     (AROUND_DONE and done))        # the verb felt it is done
            r_here = max(feel.R[state["i"]:]) if state.get("i") is not None and len(feel.R) > state["i"] else -np.inf
            if who != "hand" and g.has("constrained", who):
                ax = np.asarray(g.axis[who], float); offs = [ax, -ax]
            else:
                offs = [np.array(v, float) for v in AROUND]
            if arrived and feel.pattern is not None:                     # going further the warmest way: warmer
                if r_here > feel.pattern["r"] + 0.01 * feel.scale and feel.pattern["k"] < PATTERN_MAX:   # still?
                    feel.pattern["r"] = r_here; feel.pattern["k"] += 1   # further
                else:
                    feel.pattern = None                                  # no: back to feeling around
                arrived = False
            if arrived:
                feel.probe_r[feel.around % len(offs)] = r_here           # how this way felt
                feel.around += 1
                if PATTERN and unsatisfied and feel.around % len(offs) == 0 and len(feel.probe_r) >= len(offs):
                    j = max(range(len(offs)), key=lambda j_: feel.probe_r.get(j_, -np.inf))
                    feel.pattern = dict(dir=offs[j], k=1, r=feel.probe_r[j]); feel.probe_r = {}
            state["prev"] = now.copy(); state["i"] = len(feel.R)
            if feel.pattern is not None and not (PATTERN and unsatisfied):
                feel.pattern = None
            if feel.pattern is not None:
                state["last"] = g_ + feel.pattern["dir"] * FEEL_AROUND * 2 ** feel.pattern["k"]
                return who, state["last"]
            if feel.around and feel.around % len(offs) == 0 and feel.cycled != feel.around:
                feel.cycled = feel.around                                # a round of feeling around is over:
                felt_best = max(feel.R) if feel.R else -np.inf           # if it is not yet what success feels like,
                unmet = self.aspiration is not None and felt_best < UNMET * self.aspiration   # and nothing improved,
                feel.level = min(feel.level + 1, WIDEST) if unmet and felt_best <= feel.round_best else 0   # look wider
                feel.round_best = felt_best
            state["last"] = g_ + offs[feel.around % len(offs)] * FEEL_AROUND * 2 ** feel.level
            return who, state["last"]
        O_now = [O]

        trail, rs, felt_any = [], [], [False]                            # (the felt moment: mw_done)
        path_ = []                                                       # (things' positions, every step)

        def moment(R, things, who_):
            """How this moment feels, for "done" (mw_done.Done.moment)."""
            from step1.external.mw_done import Done
            hand = O_now[0][0, 0:3]; k_ = who_ if isinstance(who_, (int, np.integer)) else None
            p_ = things[k_] if k_ is not None else hand
            trail.append(p_.copy()); del trail[:-6]
            still = len(trail) == 6 and np.linalg.norm(trail[-1] - trail[0]) < 0.002
            best = max(max(feel.R) if feel is not None and feel.R else R, R)
            trend = R - rs[-5] if len(rs) >= 5 else 0.0
            return Done.moment(R, best, self.felt_success, still, k_ is not None and np.linalg.norm(hand - p_) < 0.05,
                               k_ is not None and g.has("constrained", k_), trend)

        def sense(O_, R, info=None, who_=None):
            """One felt step. Returns whether it felt like success: the reward felt as success did in practice, or
            the moment felt like "done" (mw_done), or, in practice, the parent said so."""
            O_now[0] = O_
            things = np.stack([_pos(u, j) for j in range(g.n)]) if g.n else np.zeros((0, 3))
            if STRUCTURE == "act":
                path_.append(things.copy())                             # (how things moved: _feel_structure)
            felt = bool(felt_reward and self.felt_success and R >= WON * self.felt_success)
            if felt_reward and self.done is not None and (self.naming or not felt):
                x = moment(R, things, who_)
                if self.naming and info is not None:
                    self.done.teach(x, info["success"] > 0)             # the parent names it, or says nothing
                elif not felt and DONE_USE == "brake":
                    pd = self.done.p(x)
                    if feel is not None:                                # how done the task has felt (analysis)
                        feel.done_felt = getattr(feel, "done_felt", []); feel.done_felt.append(pd)
                    if feel is not None and self.done.feels(x):         # it may be done already: the brake on
                        feel.done_eps = getattr(feel, "done_eps", set()); feel.done_eps.add(feel.n_ep)   # the jump
                        feel.maybe_done = len(feel.done_eps) >= BRAKE_N     # (mw_jump), once it has replicated
                elif not felt:
                    felt = self.done.feels(x)                           # alone: it feels like "done"
            if self.naming and info is not None and info["success"] > 0:
                felt = True                                             # "done!": the parent says so
            rs.append(R)
            box = jf is not None and jf.get("sandbox")                   # a schema's experiment: felt, not believed yet
            if felt_reward and feel is not None and self.felt_success and R >= WON * self.felt_success:
                if box:
                    jf["won_at"] = (O_[0, 0:3].copy(), things)
                else:
                    feel.won_at = (O_[0, 0:3].copy(), things)           # it felt like success
            if felt_reward and ins is not None:                          # (insight watches experiments too)
                ins.see(O_[0, 0:3], things, start[0], R, WON * self.felt_success if self.felt_success else None,
                        felt=felt if self.done is not None or self.naming else None)
            if felt_reward and feel is not None:
                turns = np.stack([O_[0, MO.OBJ[j][1]] for j in range(g.n)]) if g.n <= len(MO.OBJ) else None
                if box:                                                  # kept apart: believed after the episode only
                    jf["buffer"].append((O_[0, 0:3].copy(), things, R, O_[0, 3], turns))   # if it beat what was felt
                    jf["peak"] = max(jf["peak"], R); jf["won"] = jf["won"] or felt     # before (believe_experiment)
                else:
                    feel.sense(O_[0, 0:3], things, R, O_[0, 3], turns)
            felt_any[0] = felt_any[0] or felt
            return felt
        pay = min(self.debt, budget); self.debt -= pay; budget -= pay   # real experiments are paid for in steps
        scene_key = key0                                                 # (things where they were at the start)
        if END == "felt":                                                # what MU has felt of the scene's solids
            from step1.external.mw_felt import touch, places_to_touch
            fmap = self.fmaps.setdefault(scene_key, _new_fmap())
            for j in range(g.n):                                         # a thing at rest rests on something
                fmap.add(P[j][:2], P[j][2] - (0.02 if P[j][2] > 0.02 else P[j][2]))
            got = feel.guess() if feel is not None and felt_reward else None
            if ins is not None and ins.target(P) is not None:            # insight: a test re-enacts what MU did,
                got = None                                               # and a cause found needs no feeling for
            if got is not None and got[0] != "hand" and budget > TOUCH_SPARE and \
                    (not len(fmap) or np.min(np.linalg.norm(fmap.P - got[1][None, :2], axis=1)) > TOUCH_NEAR):
                used = touch(pool, i, fmap, places_to_touch(P[got[0]], got[1], n_way=TOUCH_WAY),
                             budget=budget - TOUCH_SPARE)
                budget -= used                                           # felt for real, paid from this episode
                O = pool._last[i][0]
        if feel is not None:                                    # which reading of the votes to act on (mw_feel)
            feel.start_episode(felt_reward, FELT_SUCCESS * self.felt_success if self.felt_success else None)
        def search_next():
            """The verb is done where MU believed the goal is, and the episode did not end: a near miss. The next place
            near the belief to try, or None when all have been tried."""
            mine = explained()
            got = mine or (feel.guess() if feel is not None else None)
            if got is None:
                return None
            offs = near(got[0])
            if search["i"] >= len(offs):
                return None
            search["off"] = offs[search["i"]]; search["i"] += 1
            return (got[1] if mine is not None else place(got[0], got[1])) + search["off"]
        won = (lambda t_: setattr(feel, "won_try", t_)) if felt_reward and feel is not None and REMEMBER == "try" and \
            self.felt_success else None
        if won is not None and jf is not None and jf.get("sandbox"):     # (in quarantine too)
            won = (lambda t_: jf.__setitem__("won_try", t_))
        prefer = feel.won_try["verb"] if REMEMBER == "try" and not felt_reward and feel is not None and \
            feel.won_try is not None else None
        if ins is not None and ins.verb() is not None:                   # how the cause was brought about (or,
            prefer = ins.verb()                                          # testing the same try again, that try's)
        if ins is not None and felt_reward and self.felt_success:        # the try of each moment of felt success
            won = (lambda t_, f_=won: (ins.by(t_), f_ and f_(t_)))
        clean = budget >= TEST_FULL and not probed                       # a fair test: nothing moved first, and
                                                                         # the steps to act
        start[0] = np.stack([_pos(u, j) for j in range(g.n)])           # (after experiments and touch)
        out = self._episode(pool, i, O, g, aim, sense, budget, watch, stop=not felt_reward, scene=scene_key,
                            search_next=search_next if EVAL_SEARCH and not felt_reward else None, on_won=won,
                            prefer=prefer,
                            felt_best=(lambda: max(feel.R) if feel.R else 0.0) if felt_reward and feel is not None
                            else None, sandbox=bool(jf is not None and jf.get("sandbox")))
        if feel is not None:
            feel.end_episode()
        if jf is not None and jf.get("sandbox"):                         # the experiment's moments: believed only if
            jf["believed"] = believe_experiment(feel, jf, self.felt_success, felt_any[0])   # it beat all felt before
        if STRUCTURE == "act" and len(path_) > 20:
            self._feel_structure(key0, np.stack(path_))
        if ins is not None:
            ins.episode_end(clean)
        if imp is not None:                                              # how it went: progress, and what the
            self._jumped(feel, imp, jf, felt_any[0])                     # jump did, felt
        if SEARCH_KEEP and not felt_reward and feel is not None and out["success"]:
            feel.search.update(i=snapshot["i"], off=snapshot["off"])     # it worked: the same again next time
        out["felt"] = felt_any[0]                                        # some moment felt like success
        return out

    def _episode(self, pool, i, O, g0, aim, sense, budget, watch, stop, felt_best=None, search_next=None, on_won=None,
                 prefer=None, scene=None, sandbox=False):
        """The loop of one episode: choose an approach for what the goal is about and where (aim() gives both, and is
        asked again every REAIM steps), act it, feel failure and change approach (see the module's docstring). stop:
        the episode ends at Meta-World's success, as the benchmark's evaluation does, so MU knows it succeeded; else it
        goes on to the end and MU is never told (the meta-test's adaptation episodes): what it learns then comes only
        from what it felt. Meta-World's success flag is otherwise used only to report the result. felt_best(): the best
        reward MU has felt in this task, when it feels the reward: then a try is worth the best reward it brought,
        relative to that (what felt best is what MU keeps), and the episode's story is the try that felt best.
        sandbox: a schema's experiment (SCHEMA): nothing it does is written into the gut, the motor gut, the sides
        felt, or a story (quarantine: an experiment's tries are not experience of the approach)."""
        u = pool.envs[i].unwrapped
        who, goal = aim(); tried, t, won, first, last, v, round_ = [], 0, False, -1, None, 0.0, []
        P0 = np.stack([_pos(u, j) for j in range(g0.n)]) if g0.n else np.zeros((0, 3))
        g, k, w, placed, rel = g0, None, None, 0, {}
        best_try = None                                              # (worth, story, verb, g, k, w) of the best try
        via_ = [None]                                                # the way around, when there is one
        over_ = [None]                                               # what a carried thing must pass over (SEEN_CLEAR)
        gdir = [np.zeros(3)]; sides_tried = []                       # the goal's direction; press sides tried
        if scene is None:
            scene = tuple(np.round(np.asarray(u._get_pos_objects())[:3 * pool.layout.n_obj], 2))

        def situation(who_, goal_):
            nonlocal g, k, w, placed, rel
            k = who_ if who_ != "hand" else (0 if g0.n else None)
            if who_ == "hand" or k is None:
                g, w = g0, np.zeros(3); return
            p = _pos(u, k); D = goal_ - p; w = way(D / max(np.linalg.norm(D), 1e-9), p, pool.body)
            gdir[0] = D / max(np.linalg.norm(D), 1e-9)
            if END == "sim":                                         # imagine the end (MU_END)
                rel, n_ = goal_relations(pool, i, k, goal_)
            elif END == "felt" and not g0.has("free", k):            # only a thing MU found to be free is
                rel, n_ = {}, 0                                      # imagined elsewhere (as with the simulator)
            elif END == "felt":
                from step1.external.mw_felt import felt_goal_relations
                half = np.array([0.02, 0.02, p[2] if p[2] > 0.005 else 0.02])
                rel, n_ = felt_goal_relations(self.fmaps.setdefault(scene, _new_fmap()), p, half, goal_)
            else:
                rel, n_ = {}, 0
            placed += n_; g = with_goal(g0, k, rel)
            via_[0] = None
            seen_ = self.now.get("seen")
            if SEEN_CLEAR and seen_ is not None:                     # the highest thing seen in its way, cleared
                half_ = max(float(p[2]) - seen_.under(p), 0.01)
                over_[0] = seen_.path_top(p, goal_) + half_ + 0.02
        situation(who, goal)
        while t < budget and not (won and stop):
            if who == "hand":                                       # the goal is the hand's own: go there
                st = MS.Story(g0, roles={}, sentence=[("reach_goal",)], valence=1.0, source="the hand's goal")
                st.info = dict(way=np.zeros(3), verb="reach")
            else:
                ranked = [c for c in self.candidates(g, k, w, fresh=not tried) if c[1].info["verb"] not in round_
                          and c[1].info["verb"] != "carry_around"]
                if not ranked and round_ and AROUND_ON and "carry_around" not in tried and k is not None \
                        and {"straight_blocked", "over_blocked"} <= set(rel):
                    via_[0] = detour(pool, i, k, goal)       # an impasse with both ways blocked: the MU jump,
                    if via_[0] is not None:                  # re-described: is there a way around?
                        jump = MS.Story(g, roles={"target": k}, sentence=VERBS["carry_around"], valence=1.0,
                                        source="a way around (imagined at an impasse)")
                        jump.info = dict(way=w, verb="carry_around"); ranked = [(1.0, jump)]
                if not ranked and round_:                    # every approach has failed once: go round again, the
                    round_ = []; continue                    # least bad first, from where things now are
                if not ranked:
                    break
                first = [c for c in ranked if prefer is not None and not tried and c[1].info["verb"] == prefer]
                st = (first or ranked)[0][1]; round_.append(st.info["verb"])   # (what felt like success, first)
            verb = st.info["verb"]; tried.append(verb); last = st
            side, behind_ = self.press_side((scene, k), gdir[0], sides_tried) if verb == "press" and k is not None \
                and SIDES_ON else (None, True)
            manner = None if behind_ else side                      # behind: the press as it always was
            th_ = st.info.get("theta") if MOTOR != "designed" and k is not None else None   # how (mw_motor)
            if th_ is not None:
                from step1.external.mw_motor import frame as _mframe
                F_ = _mframe(_pos(u, k), pool.body); manner = None
            else:
                F_ = None
            ex = Executor(st.sentence, {"target": k} if k is not None else {}, rests=RESTS & set(rel) != set(),
                          via=via_[0], side=manner, theta=th_, frame=F_,
                          over_z=over_[0])
            S = {key: x[None] for key, x in pool.sense_one(i).items()}
            x0 = _pos(u, k) if k is not None else O[0, 0:3].copy(); since = 0; moved_on = False; r_try = -np.inf
            while t < budget and not (ex.stuck[0] or (won and stop)):
                Ov = O.copy(); Ov[0, MO.GOAL] = goal                 # the executor goes where MU believes the goal is
                A = ex.act(MO.objects(Ov, S, n_obj=pool.layout.n_obj), S) if not ex.done[0] else \
                    np.array([[0, 0, 0, 1.0 if verb != "reach" else -1.0]], np.float32)   # there: hold on
                O, R, done, info, S = pool.step_one(i, A[0]); t += 1; since += 1; r_try = max(r_try, R)
                felt_now = sense(O, R, info, who) if sense is not None else False
                if on_won is not None and (felt_now or R >= WON * self.felt_success) and who != "hand":   # it felt
                    on_won(dict(verb=verb, goal=np.asarray(goal, float).copy(), who=who))   # like success: the try
                if info["success"] > 0 and not won:
                    won, first = True, t
                if watch is not None:
                    watch(u, dict(t=t, verb=verb, analog=st.source, tries=len(tried), won=won, graph=g))
                if since >= REAIM:                                   # think again about where the goal is
                    since = 0; who2, goal2 = aim(bool(ex.done[0]))
                    if who2 != who:
                        who, goal = who2, goal2; situation(who, goal); moved_on = True; break
                    if np.linalg.norm(goal2 - goal) > AIM_MOVED:
                        goal = goal2; situation(who, goal)
                        if ex.done[0]:
                            ex = Executor(st.sentence, {"target": k} if k is not None else {},
                                          rests=RESTS & set(rel) != set(), via=via_[0], side=manner, theta=th_,
                                          frame=F_, over_z=over_[0])
                if ex.done[0] and stop and not won and since >= REAIM - 1:
                    nxt = search_next() if search_next is not None else None
                    if nxt is None:
                        break                                        # done but no success: another approach
                    goal = nxt; situation(who, goal); since = 0      # a near miss: the same approach, a bit off
                    sent = st.sentence
                    if SEARCH_HOLD and k is not None and sent[0][0] == "grasp" and ex._touch(S, 0, "target"):
                        sent = [("carry", "target")]                 # still in the hand: just move it there
                    ex = Executor(sent, {"target": k} if k is not None else {},
                                  rests=RESTS & set(rel) != set(), via=via_[0], side=manner, theta=th_, frame=F_,
                          over_z=over_[0])
            if moved_on:
                continue
            x1 = _pos(u, k) if k is not None else O[0, 0:3]
            prog = (np.linalg.norm(goal - x0) - np.linalg.norm(goal - x1)) / max(np.linalg.norm(goal - x0), 1e-9)
            known = won and stop                         # MU knows it succeeded only when the episode ends on it
            felt_won = False
            if felt_best is not None and self.valence == "felt" and self.felt_success:   # how good it felt,
                v = float(np.clip(r_try / self.felt_success, 0.0, 1.0)); bad = v < 0.5       # against success
            elif self.valence == "success" and not stop and self.felt_success:   # an episode that does not end
                felt_won = r_try >= FELT_SUCCESS * self.felt_success      # at success (adaptation): MU knows it
                v = 1.0 if felt_won else 0.0 if ex.stuck[0] else float(np.clip(prog, 0.0, 1.0))   # succeeded when
                bad = ex.stuck[0] and not felt_won                         # it felt like success did in practice
            elif not stop and FELT_STALL and prog >= ARRIVED:   # an episode that does not end at success
                v = float(np.clip(prog, 0.0, 1.0)); bad = False      # (adaptation): a thing that stopped where MU
            else:                                                    # believes the goal is got there; it did not fail
                v = 1.0 if known else 0.0 if ex.stuck[0] else float(np.clip(prog, 0.0, 1.0))
                bad = ex.stuck[0] and not known
            if self.trace is not None:                   # (analysis: every try, as it went)
                self.trace.append(dict(verb=verb, theta=th_, events=list(ex.events[0]), prog=float(prog), v=float(v),
                                       who=who, won=bool(won), t=t, touched=bool(ex.touched[0]),
                                       goal=np.asarray(goal, float).round(3).tolist(), x0=np.asarray(x0).round(3).tolist(),
                                       x1=np.asarray(x1).round(3).tolist(), r=float(r_try)))
            if k is not None and who != "hand":
                if side is not None:                     # how pressing this thing from that side went (its own)
                    sides_tried.append(side)
                    if not sandbox:
                        self.manners.setdefault((scene, k), []).append((side, 2 * v - 1, MARK if bad else 1.0))
                if (behind_ or v > 0.5) and not sandbox:   # how it felt (a failed try is frustration); a side MU
                    self.gut.write(felt(g, k, w, verb, fresh=len(tried) == 1), 2 * v - 1,   # was only trying out
                                   MARK if bad else 1.0)                                    # is the thing's, not the verb's
                if th_ is not None and self.motor is not None and not sandbox:   # ... and how it was done, felt
                    from step1.external.mw_motor import motor_value    # by its contact events (a somatic marker)
                    mv = motor_value(verb, ex, x1 - x0, gdir[0], prog)
                    self.motor.feel(self.motor_x(g, k, w, verb), verb, th_, mv, MARK if mv < 0 else 1.0)
                    if verb in ("carry", "carry_over", "carry_around"):   # (each grasp of this thing in the
                        if not hasattr(self, "grasp_tally"):                # task: tried, held; MU_GRASP_SEEN_AFTER)
                            self.grasp_tally = {}
                        tl = self.grasp_tally.setdefault(((self.now or {}).get("scene"), k), [0, 0, False])
                        tl[0] += 1; tl[1] += int(mv >= 0.5)
                if best_try is None or v > best_try[0]:
                    best_try = (v, st, verb, g, k, w, th_)
            still = 0                                    # after a failed try, let go and wait until things are still
            while k is not None and not (won and stop) and t < budget and still < 3:
                x_before = _pos(u, k)
                O, R, done, info, S = pool.step_one(i, np.array([0, 0, 0, -1.0], np.float32)); t += 1
                if sense is not None:
                    sense(O, R, info, who)
                still = still + 1 if np.linalg.norm(_pos(u, k) - x_before) < SETTLE * MO.DT else 0
                if info["success"] > 0 and not won:
                    won, first = True, t
                if watch is not None:
                    watch(u, dict(t=t, verb="wait", analog=st.source, tries=len(tried), won=won, graph=g))
            if stop is False and who != "hand" and (not ex.stuck[0] or felt_won):
                round_ = round_[:-1]                     # it went: keep to this approach for the next aim
        if STORY == "last" and last is not None and k is not None and who != "hand":
            best_try = (v, last, tried[-1], g, k, w, last.info.get("theta"))   # (ablation: the last try, before 5.166)
        if best_try is not None and not sandbox:                    # the attempt becomes a story: its best try
            v_, st_, verb_, g_, k_, w_, th_b = best_try
            st = MS.Story(g_, roles={"target": k_}, sentence=list(st_.sentence), valence=v_,
                          source=f"{pool.task} world {i}")
            st.info = dict(way=w_, verb=verb_, moved=_pos(u, k_) - P0[k_], theta=th_b); self.memory.write(st)
        return dict(success=won, first=first, steps=t, tried=tried, target=k, who=who, goal=goal, graph=g.describe(),
                    scene=g, imagined=g.steps, placed=placed, analog=last.source if last is not None else "", way=w)
