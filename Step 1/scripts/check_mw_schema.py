"""Checks for schema experiments (mw_relate.induce, schema_places; MU_SCHEMA in mw_mind), in seconds:
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/check_mw_schema.py --rel <P_rel_s0.pkl> [--orig <old mw_mind.py>]
  (--rel: a mind with the parent's pointing, teach_relations_mw.py --mind results/box_mw/mw_learned/minds/P_s0.pkl
   --out <P_rel_s0.pkl> --train dev --goals 5, about a minute; --orig: a copy of mw_mind.py from before MU_SCHEMA)

a. Pickles only. A parent-taught mind's explanations (results/box_mw/mw_brake/minds/C_s0.pkl: the parent's pointing and
   MU's own) give a wall schema from push-wall and reach-wall, its height alone free, swept in at most 6 places. MU's
   own explanations alone (results/box_mw/mw_learned/minds/P_s0.pkl) give no wall schema, and one task's explanations
   alone give none. Every schema found is shown, and those of --rel (the parent's pointing at 5 goals of each training
   task, with P_s0's own: what MU_EXPLAIN=both reads).
b. Scenes only (MU looks, mw_see.SeenMap.look, and reads the scene, mw_relate.Scene; nothing is done). For goals 0-2 of
   each development task, where --rel's schemas put the goal, against the lesion (as many places, at random in reach).
   It passes if pick-place-wall has a place within its success radius (0.07 m) of the hidden goal in at least 2 of 3
   goals, each binding's highest place comes first, things on a path stay unbound (the mind binds schemas for free
   things only; here the thing's joint stands in for what MU finds it is), and the lesion's places differ from the
   bound ones in every bound scene. Pick-place-wall's goals 0-19 are reported too.
c. The quarantine, on a synthetic mw_feel.Feel (mw_mind.believe_experiment): an experiment's moments leave goals from
   feel exactly as they were unless its best took the reward past the jump's KEEP over the best felt before (or it
   felt like success); then they are believed as if felt when they were.
d. MU_SCHEMA unset or "0": the same actions, step for step, as mw_mind before MU_SCHEMA (--orig), over a short meta-test
   (pick-place-wall goal 0: 4 adaptation episodes and 1 evaluation episode of 60 steps, a jump among them; the box's
   switches, the learned models results/box_mw/mw_learned/models/L_s0), with P_s0 and with --rel (MU_EXPLAIN=both:
   the old analogy acts); the schema code is never reached; and MU_SCHEMA=1 without explanations is the same too.
e. MU_SCHEMA=1 and lesion, the same short meta-test with --rel and a fifth adaptation episode: stuck, MU's first jump
   is the experiment, for at most 2 episodes, at the bound places (the lesion's elsewhere), tried in turn, the second
   episode going on from where the first left off; its episodes write nothing into the gut, the motor gut or a story,
   leave the votes as they were unless the rule believes them, and are kept by the repeat like any episode.
If a or b fails, the checks stop there: the premise of the experiments does not hold.
"""
import argparse
import copy
import importlib.util
import os
import pickle
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                                                   # noqa: E402
from step1.external import mw_relate as MR                          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rel", required=True, help="a mind with the parent's pointing (teach_relations_mw.py --goals 5)")
ap.add_argument("--orig", default=None, help="a copy of mw_mind.py from before MU_SCHEMA (d compares against it)")
a = ap.parse_args()
t0 = time.time()
C = "results/box_mw/mw_brake/minds/C_s0.pkl"
P = "results/box_mw/mw_learned/minds/P_s0.pkl"
MODELS = "results/box_mw/mw_learned/models/L_s0"
RADIUS = 0.07                                                        # pick-place-wall's success radius (m)


def extra(path):
    t = pickle.load(open(path, "rb"))
    return t[3] if len(t) > 3 and isinstance(t[3], dict) else {}


def stop(why):
    print(f"FAILED: {why}\nstopping here ({time.time() - t0:.1f} s)")
    sys.exit(1)


# a. pickles only
c, p, r = extra(C), extra(P), extra(a.rel)
both = list(c.get("explanations") or []) + list(c.get("own_explanations") or [])
schemas = MR.induce(both)
print(f"a. {C}: {len(c.get('explanations') or [])} of the parent's explanations and "
      f"{len(c.get('own_explanations') or [])} of MU's own -> {len(schemas)} schemas:")
for s in schemas:
    print(f"   {s.describe()}; {len(s.offsets())} place(s) per binding")
walls = [s for s in schemas if s.kind == "wall"]
ok = len(walls) == 1 and {"push-wall-v3", "reach-wall-v3"} <= set(walls[0].tasks) and walls[0].free == 2 and \
    len(walls[0].offsets()) <= 6
print(f"   the wall schema: {'from ' + ', '.join(walls[0].tasks) if walls else 'none'}; free: "
      f"{MR.AXES[walls[0].free] if walls and walls[0].free is not None else '-'}; "
      f"{len(walls[0].offsets()) if walls else 0} places per wall")
if not ok:
    stop("no wall schema from push-wall and reach-wall with only its height free, in at most 6 places")
if any(len(s.tasks) < 2 for s in schemas):
    stop("a schema from one task")
own = list(p.get("own_explanations") or [])
mine = MR.induce(own)
print(f"   {P}: {len(own)} of MU's own explanations (kinds: "
      f"{', '.join(sorted({e.kind for e in own}))}) -> {len(mine)} schemas"
      + "".join(f"\n      {s.describe()}" for s in mine))
if any(s.kind == "wall" for s in mine):
    stop("a wall schema from MU's own explanations alone")
alone = {}
for e in both:
    alone.setdefault(MR.task_of(e), []).append(e)
single = {t: len(MR.induce(es)) for t, es in alone.items()}
print(f"   each task's explanations alone ({len(single)} tasks, the parent's and MU's own together): "
      f"{sum(single.values())} schemas")
if any(single.values()):
    stop(f"schemas from one task alone: {[t for t, n in single.items() if n]}")
rel_ex = list(r.get("explanations") or []) + list(r.get("own_explanations") or [])
rel = MR.induce(rel_ex)
print(f"   {a.rel}: {len(r.get('explanations') or [])} of the parent's explanations and "
      f"{len(r.get('own_explanations') or [])} of MU's own (MU_EXPLAIN=both) -> {len(rel)} schemas:"
      + "".join(f"\n      {s.describe()}; {len(s.offsets())} place(s) per binding" for s in rel))
if any(len(s.tasks) < 2 for s in rel) or not any(s.kind == "wall" and s.free == 2 for s in rel):
    stop(f"{a.rel}: a schema from one task, or no wall schema with its height free")
print(f"a. passed ({time.time() - t0:.1f} s)")

# b. scenes only
from dev_eval_mw import DEV_TEST                                     # noqa: E402
from step1.external import mw_mind as MM                            # noqa: E402
from step1.external.mw_pool import MWPool                            # noqa: E402
from step1.external.mw_probe import _free                            # noqa: E402
from step1.external.mw_see import SeenMap                            # noqa: E402


def scene(task, seed):
    """The scene of a goal as the meta-test sets it, looked at; the hidden goal; the pool (to close)."""
    pool = MWPool(1, task, seed=seed, goal_hidden=True); pool.reset([seed]); pool.hold_task(); pool.reset([seed])
    u = pool.envs[0].unwrapped; Pk = np.stack([MM._pos(u, k) for k in range(pool.layout.n_obj)])
    return pool, SeenMap.look(pool, 0, things=Pk), np.asarray(u._target_pos, float), tuple(np.round(Pk.ravel(), 2))


print(f"b. where {a.rel}'s schemas put the goal, goals 0-2 of each development task (distance of the nearest place to "
      f"the hidden goal; lesion: as many places, at random in reach)")
near_ppw, first_high, path_bound, apart, n_bound = [], True, [], [], 0
for task in DEV_TEST:
    for seed in range(3):
        pool, seen, goal, key = scene(task, seed); line = []
        for k in range(pool.layout.n_obj):
            sc = MR.Scene.read(seen, k, body=pool.body); free = _free(pool, 0, k) is not None
            got = MR.schema_places(sc, rel)                            # (ungated: what the scene alone binds)
            if not free:                                               # a thing on a path keeps the "end" frame
                path_bound += [(task, seed, k)] if got else []
                line.append(f"thing {k} on a path: unbound" + (f" (the scene alone would bind {len(got)} places)"
                                                                if got else ""))
                continue
            if not got:
                line.append(f"thing {k} free: unbound ({len(sc.structures)} structures: "
                            f"{', '.join(s.kind for s in sc.structures) or 'none'})")
                continue
            les = MR.schema_places(sc, rel, lesion=True, key=key); n_bound += 1
            bind = {}
            for q, s, at in got:
                bind.setdefault((id(s), id(at)), []).append(q)
            first_high &= all(np.isclose(qs[0][2], max(q[2] for q in qs)) for qs in bind.values())
            gap = float(min(np.linalg.norm(q - q2) for q, _, _ in les for q2, _, _ in got))
            apart.append(gap if len(les) == len(got) else -1.0)
            d = float(min(np.linalg.norm(q - goal) for q, _, _ in got))
            dl = float(min(np.linalg.norm(q - goal) for q, _, _ in les))
            what = sorted({f"{s.goal} the {s.kind}" for _, s, _ in got})
            line.append(f"thing {k} free: {len(got)} places ({'; '.join(what)}), first at "
                        f"{np.round(got[0][0], 3).tolist()}, nearest {d:.3f} m (lesion: {len(les)} places, nearest "
                        f"{dl:.3f} m, none within {gap:.3f} m of a bound one)")
            if task == "pick-place-wall-v3":
                near_ppw.append(d)
        print(f"   {task:22s} goal {seed} at {np.round(goal, 3).tolist()}: " + "; ".join(line))
        pool.close()
hit = sum(d <= RADIUS for d in near_ppw)
far = []                                                             # pick-place-wall's goals 0-19 (reported)
for seed in range(20):
    pool, seen, goal, key = scene("pick-place-wall-v3", seed)
    got = MR.schema_places(MR.Scene.read(seen, 0, body=pool.body), rel); pool.close()
    far.append(float(min(np.linalg.norm(q - goal) for q, _, _ in got)) if got else np.inf)
print(f"   pick-place-wall: a place within {RADIUS} m in {hit} of goals 0-2 (nearest "
      f"{[round(d, 3) for d in near_ppw]}), in {sum(d <= RADIUS for d in far)} of goals 0-19 (nearest "
      f"{[round(d, 3) for d in far]}); each binding's highest "
      f"place first: {first_high}; things on a path bound: 0 (the scene alone would bind {len(path_bound)}); the "
      f"lesion's places apart from the bound ones in {sum(x > MR.APART for x in apart)} of {n_bound} bound scenes")
if len(near_ppw) < 3 or hit < 2:
    stop(f"pick-place-wall has a place within {RADIUS} m of the goal in only {hit} of 3 goals")
if not first_high:
    stop("a binding's first place is not its highest")
if not all(x > MR.APART for x in apart):
    stop("the lesion's places are not apart from the bound ones in every bound scene")
print(f"b. passed ({time.time() - t0:.1f} s)")

# c. the quarantine, on a synthetic Feel
from step1.external import mw_jump as MJ                            # noqa: E402
from step1.external.mw_feel import Feel                              # noqa: E402
FS = 10.0                                                            # what success felt like in practice


def moment(p, goal, rise=0.0):
    """A moment of a thing held at p (the hand just above it): the nearer the goal, the better it feels."""
    p = np.asarray(p, float)
    r_ = float(0.5 * FS * np.exp(-np.linalg.norm(p - goal) / 0.15) + rise)
    return p + [0, 0, 0.02], p[None].copy(), r_, 0.0, None


def history(goal):
    feel, rng = Feel(1, seed=0), np.random.default_rng(1)
    for t in range(150):                                             # carried about in front of the wall
        feel.sense(*moment([rng.uniform(-0.1, 0.1), rng.uniform(0.55, 0.7), rng.uniform(0.02, 0.1)], goal))
    return feel


goal = np.array([0.0, 0.88, 0.23])
base = history(goal); best = max(base.R)
there = [[0.0, 0.86, 0.2 + 0.01 * j] for j in range(40)]             # the experiment: behind the wall, up high
cases = {"below KEEP": (0.01 * FS, False), "past KEEP": (0.05 * FS, False), "felt like success": (0.0, True),
         "nothing felt": (None, False)}
for name, (lift, felt) in cases.items():
    feel = copy.deepcopy(base); before = pickle.dumps(feel)
    buf = [] if lift is None else [moment(q, goal) for q in there]
    if buf:                                                          # its best: this far above the best felt before
        scale = (best + lift) / max(mo[2] for mo in buf); buf = [(h, x, rr * scale, gr, tu) for h, x, rr, gr, tu in buf]
    jf = dict(buffer=buf, peak=max([mo[2] for mo in buf], default=-np.inf), won_at=None, won_try=None)
    took = MM.believe_experiment(feel, jf, FS, felt)
    v = MJ.value_of(jf["peak"], best, FS, felt) if buf else None
    if took:                                                         # believed: as if felt then (fed live)
        twin = copy.deepcopy(base)
        for mo in buf:
            twin.sense(*mo)
        same = all(np.array_equal(feel.votes[h], twin.votes[h]) and np.array_equal(feel.lvotes[h], twin.lvotes[h])
                   for h in feel.hyp) and feel.R == twin.R and feel.count == twin.count
        changed = pickle.dumps(feel) != before
        print(f"c. {name}: value {v:+.2f} (KEEP {MJ.KEEP}) -> believed: {len(buf)} moments fed to goals from feel "
              f"(votes changed: {changed}), as if felt when they were: {same}")
        if not same or not changed or not (v > MJ.KEEP or felt):
            stop(f"the quarantine: '{name}' was believed wrongly")
    else:
        unchanged = pickle.dumps(feel) == before
        print(f"c. {name}: value {'-' if v is None else '%+.2f' % v} (KEEP {MJ.KEEP}) -> let go: goals from feel "
              f"exactly as before: {unchanged}")
        if not unchanged or (v is not None and (v > MJ.KEEP or felt)):
            stop(f"the quarantine: '{name}' changed what MU believes, or was let go wrongly")
print(f"c. passed ({time.time() - t0:.1f} s)")

# d, e. live: a short meta-test, the box's switches
import torch                                                         # noqa: E402
from eval_mw_learned import load_models                             # noqa: E402
torch.set_num_threads(1)
LEARNED = load_models(MODELS)
BOX = dict(MU_HONEST="1", MU_STRUCTURE="act", MU_MOTOR="learned", MU_REPEAT="1", MU_JUMP="1")
TASK, SEED, ADAPT, EVAL, BUDGET = "pick-place-wall-v3", 0, 4, 1, 60
VOTES = ("votes", "lvotes", "lmass", "cvotes", "count", "hand_pairs", "pairs", "R", "H", "X", "won_at", "won_try")


def load(name, path, schema=None):
    """A fresh copy of a mind module, its switches read now: the box's, and MU_SCHEMA as given (None: unset)."""
    keep = {k_: os.environ.get(k_) for k_ in list(BOX) + ["MU_SCHEMA"]}
    os.environ.update(BOX); os.environ.pop("MU_SCHEMA", None)
    if schema is not None:
        os.environ["MU_SCHEMA"] = schema
    spec = importlib.util.spec_from_file_location(name, path); M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    for k_, v_ in keep.items():
        os.environ.pop(k_, None) if v_ is None else os.environ.__setitem__(k_, v_)
    return M


def live(M, path, explain, ev=EVAL, each=None, adapt=ADAPT):
    """The short meta-test with a mind of module M, made as dev_eval_mw.mind_for_test makes it. Returns every action
    and reward, where each episode's begin (cuts), the mind, the feel, and each episode's result. each(m, feel, e) is
    called before each episode and after the last."""
    t = pickle.load(open(path, "rb")); mem, gut, fs = t[:3]; ex = t[3] if len(t) > 3 else {}
    torch.manual_seed(0)
    m = M.MWMind(copy.deepcopy(mem), copy.deepcopy(gut), valence="progress", felt_success=fs)
    m.models = LEARNED; m.done = ex.get("done"); m.jumps = copy.deepcopy(ex.get("jumps"))
    m.motor = copy.deepcopy(ex.get("motor"))
    m.explanations = (list(ex.get("explanations") or []) if explain in ("parent", "both") else []) + \
        (list(ex.get("own_explanations") or []) if explain in ("own", "both") else [])
    pool = MWPool(1, TASK, seed=SEED, goal_hidden=True); pool.reset([SEED]); pool.hold_task()
    acts, rs, outs, cuts, feel = [], [], [], [], None
    step = pool.step_one

    def rec(i_, a_):
        out = step(i_, a_); acts.append(np.asarray(a_, np.float32).copy()); rs.append(out[1])
        return out
    pool.step_one = rec
    for e in range(adapt + ev):
        O, _ = pool.reset([SEED]); feel = feel or Feel(pool.layout.n_obj); cuts.append(len(acts))
        if each is not None:
            each(m, feel, e)
        outs.append(m.live(pool, 0, feel, O[0], budget=BUDGET, felt_reward=e < adapt))
    cuts.append(len(acts))
    if each is not None:
        each(m, feel, adapt + ev)
    pool.close()
    return np.stack(acts), np.array(rs), cuts, m, feel, outs


def never(*a_, **k_):
    raise AssertionError("the schema code was reached with MU_SCHEMA off")


new_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "step1", "external", "mw_mind.py")
before = a.orig if a.orig and os.path.exists(a.orig) else None
runs = {}
for mind, explain in ((P, "parent"), (a.rel, "both")):
    name = os.path.basename(mind)
    real = MR.induce, MR.schema_places
    MR.induce = MR.schema_places = never                             # (off: never reached)
    try:
        for arm, schema in (("unset", None), ("0", "0")):
            runs[name, arm] = live(load(f"mw_mind_{arm}", new_path, schema), mind, explain)
    finally:
        MR.induce, MR.schema_places = real
    if before:
        runs[name, "before"] = live(load("mw_mind_before", before), mind, explain)
    ref = runs.get((name, "before"), runs[name, "unset"])
    for arm in ("unset", "0"):
        A_, R_, _, m_, f_, o_ = runs[name, arm]
        same = A_.shape == ref[0].shape and bool((A_ == ref[0]).all()) and bool((R_ == ref[1]).all())
        print(f"d. {name} (MU_EXPLAIN={explain}), MU_SCHEMA {arm}: {len(A_)} steps, jumps "
              f"{[(e_, f_n, round(v_, 3)) for e_, f_n, v_ in f_.impasse.log]}; the same actions and rewards as "
              f"{'mw_mind before MU_SCHEMA' if before else 'MU_SCHEMA unset'}, step for step: {same}")
        if not same:
            stop(f"MU_SCHEMA {arm} does not act as before")
if not before:
    print("d. (no copy of mw_mind.py from before MU_SCHEMA (--orig): MU_SCHEMA \"0\" compared with unset only)")
A1 = live(load("mw_mind_1", new_path, "1"), P, "parent")
same = A1[0].shape == runs[os.path.basename(P), "unset"][0].shape and \
    bool((A1[0] == runs[os.path.basename(P), "unset"][0]).all())
print(f"d. MU_SCHEMA=1 where no schema can bind (P_s0, MU_EXPLAIN=parent: no explanations): the same actions: {same}")
if not same:
    stop("MU_SCHEMA=1 acts differently where no schema can bind")
print(f"d. passed ({time.time() - t0:.1f} s)")

# e. the experiment, live
first_places, ADAPT_E = None, ADAPT + 1                              # (one more: the experiment's second episode)
for arm in ("1", "lesion"):
    M = load(f"mw_mind_e{arm}", new_path, arm); snaps, judged, aims = [], [], []
    real_believe, real_episode = M.believe_experiment, M.MWMind._episode

    def spy(feel, jf, fs, felt, real_believe=real_believe):          # (what each experiment episode was judged on)
        best = max(feel.R) if feel.R else -np.inf; took = real_believe(feel, jf, fs, felt)
        judged.append((jf["peak"], best, felt, took, len(jf["buffer"])))
        return took

    def episode(self, pool, i, O, g0, aim, sense, budget, watch, stop, real_episode=real_episode, **kw):
        if kw.get("sandbox"):                                        # (where each aim of an experiment went)
            e_ = len(snaps) - 1

            def aim_(done=False, aim=aim):
                who_, at = aim(done); aims.append((e_, np.asarray(at, float).copy()))
                return who_, at
            return real_episode(self, pool, i, O, g0, aim_, sense, budget, watch, stop, **kw)
        return real_episode(self, pool, i, O, g0, aim, sense, budget, watch, stop, **kw)
    M.believe_experiment, M.MWMind._episode = spy, episode

    def each(m, feel, e):
        snaps.append(dict(gut=len(m.gut.v), motor=len(m.motor) if m.motor is not None else 0,
                          stories=len(m.memory.stories), votes=pickle.dumps({x: getattr(feel, x) for x in VOTES})))
    A_, R_, cuts, m, feel, outs = live(M, a.rel, "both", ev=0, each=each, adapt=ADAPT_E)
    imp, rep = feel.impasse, feel.repeat; sch = getattr(imp, "schema", None)
    if not imp.log or imp.log[0][1] != "analogy" or sch is None:
        stop(f"MU_SCHEMA={arm}: the first jump was not the schema's experiment ({imp.log})")
    e0, n = imp.log[0][0], sch["episodes"]                           # the experiment: its episodes
    pool, seen, goal, key = scene(TASK, SEED)
    bound = [q for q, _, _ in MR.schema_places(MR.Scene.read(seen, 0, body=pool.body), MR.induce(m.explanations),
                                                lesion=arm == "lesion", key=key)]; pool.close()
    same = len(sch["places"]) == len(bound) and all(np.allclose(q, b_) for q, b_ in zip(sch["places"], bound))
    if arm == "1":
        first_places = sch["places"]; same &= bool(np.isclose(sch["places"][0][2], max(q[2] for q in bound)))
    else:
        same &= min(np.linalg.norm(q - q2) for q in sch["places"] for q2 in first_places) > MR.APART
    idx = [(e_, next(j for j, q in enumerate(sch["places"]) if np.allclose(q, at))) for e_, at in aims]
    seq = [j for _, j in idx]                                        # tried in order, the second episode going on
    order = seq[0] == 0 and all(b_ - a_ in (0, 1) for a_, b_ in zip(seq, seq[1:])) and \
        {e_ for e_, _ in idx} == set(range(e0, e0 + n))
    over = n <= M.SCHEMA_EPISODES and imp.frame != "analogy"
    wrote = {x: snaps[e0 + n][x] - snaps[e0][x] for x in ("gut", "motor", "stories")}
    took = any(j[3] for j in judged)
    rule = len(judged) == n and \
        all(j[3] == (j[4] > 0 and (MJ.value_of(j[0], j[1], m.felt_success, j[2]) > MJ.KEEP)) for j in judged)
    changed = snaps[e0 + n]["votes"] != snaps[e0]["votes"]
    kept = len(rep.episodes) == ADAPT_E and all(
        np.array_equal(rep.episodes[e]["act"], A_[cuts[e]:cuts[e + 1]]) for e in range(e0, e0 + n))
    said = ["peak %.2f, felt before %.2f, felt like success %s: %s" % (j[0], j[1], j[2], "believed" if j[3] else "let go")
            for j in judged]
    print(f"e. MU_SCHEMA={arm}: jumps {[(e_, f_n, round(v_, 3)) for e_, f_n, v_ in imp.log]}; the experiment first, "
          f"in episodes {e0}-{e0 + n - 1} (then over: {over}), at {len(bound)} places "
          f"{'bound, highest first' if arm == '1' else 'at random, none where the bound ones are'}: {same} (first "
          f"{np.round(sch['places'][0], 3).tolist()}); aimed at, in turn ((episode, place)): {idx}, in order: {order}; "
          f"written into the gut, the motor gut, stories during it: {wrote}; judged {said} by the rule: {rule}; the "
          f"votes changed: {changed}; kept by the repeat, motion for motion: {kept}")
    if not (same and order and over and rule and kept and not any(wrote.values()) and changed == took):
        stop(f"the experiment (MU_SCHEMA={arm}) did not act as designed")
print(f"e. passed ({time.time() - t0:.1f} s)\nall checks passed ({time.time() - t0:.1f} s)")
