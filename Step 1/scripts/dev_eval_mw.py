"""The development split with the goal hidden (Meta-World's meta-test protocol), in parallel (OBS 5.170):
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/dev_eval_mw.py --goals 10 --workers 12 \
      --mind results/mw_mind/dev_mind_<config>.pkl --out results/mw_mind/dev_<config>.txt [--valence progress]

The configuration is what the MU_* switches of mw_mind and mw_feel say. Play and practice in the 35 dev-train tasks run
once for it and are cached (--mind; delete the file when the code changes). Then every (task, goal) of the ten
never-played DEV_TEST tasks is its own meta-test (a task drawn and held, ten adaptation episodes with the reward felt,
three evaluation episodes without it), each in a worker process, from a copy of the practised mind. The results are
the same as control_mw_mind.py dev-practised's, which runs them one after another.

Why: four goals per task could not tell configurations apart. The same mind scored 81/120 on the four goals used
during development and 58/120 on four new ones, and changes that only reordered ties moved tasks by 3 of 12.
"""
import argparse, copy, os, pickle, sys, time, warnings
import multiprocessing as mp

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np                                                               # noqa: E402

DEV_TEST = ['assembly-v3', 'button-press-v3', 'button-press-wall-v3', 'disassemble-v3', 'faucet-open-v3', 'hammer-v3',
            'handle-pull-side-v3', 'pick-out-of-hole-v3', 'pick-place-wall-v3', 'stick-push-v3']   # seed 2026, 2026-10-20
SWITCHES = ("MU_LESION", "MU_NO_PLAY", "MU_NO_PRACTICE", "MU_PARENT", "MU_PARENT_REFER", "MU_NAMING", "MU_DONE", "MU_JUMP", "MU_JUMP_MEMORY", "MU_JUMP_REGRET", "MU_DONE_USE", "MU_BRAKE_N", "MU_RELATE_LESION", "MU_RELATE_PRIOR", "MU_EXPLAIN", "MU_MOTOR", "MU_HONEST", "MU_PARENT_HOW", "MU_PLAY_TRIALS", "MU_LIFT_TRIES", "MU_POKE_REPEATS", "MU_POKE_INNATE", "MU_HONEST_PLAY", "MU_HONEST_PRACTICE", "MU_PLACES", "MU_GOAL_PLACES", "MU_PLAY_SEED", "MU_PRACTICE_SEED", "MU_PRACTICE_EPISODES", "MU_GUT_LOCAL", "MU_POINT", "MU_SIDES", "MU_FELT_STALL", "MU_AROUND_FIX", "MU_SATISFY", "MU_PATTERN", "MU_FEEL_RECENT", "MU_INSIGHT", "MU_INSIGHT_DOUBT", "MU_EVAL_SEARCH", "MU_REMEMBER", "MU_SEARCH_DOWN", "MU_SEARCH_HOLD", "MU_SEARCH_KEEP", "MU_REGRASP", "MU_AROUND_DONE", "MU_AROUND_KEEP", "MU_REAL_EXPERIMENT", "MU_UNSURE", "MU_STRUCTURE", "MU_SEEN_CLEAR", "MU_MOTOR_ANALOGY", "MU_SIDE3D", "MU_FELT_DESCENT", "MU_TARGETED", "MU_TOUCH_WAY", "MU_FEEL_LEVEL", "MU_FEEL_TURN", "MU_FEEL_CELLS", "MU_FEEL_TWO", "MU_AROUND",
            "MU_STORY", "MU_END", "MU_REPEAT", "MU_REPEAT_GAIN", "MU_EVAL_BOTH", "MU_SCHEMA", "MU_PERTURB",
            "MU_RATCHET", "MU_MOTOR_PARTS", "MU_GRASP_HIGH", "MU_GRASP_SEEN", "MU_GRASP_SEEN_AFTER")
_MIND = None


def build(path, valence, train="dev", only=None):
    """Play, then practice, in the dev-train tasks (train "dev") or in all 45 of ML45's training tasks ("all", for ML45's
    test tasks); the practised mind is saved to `path`."""
    import metaworld.env_dict as ED
    from step1.external import mw_mind as MM
    dev_train = [t for t in ED.ML45_V3["train"] if train == "all" or t not in DEV_TEST]
    dev_train = only.split(",") if only else dev_train                 # (a rehearsal: a few tasks)
    if os.environ.get("MU_NO_PLAY") == "1":                            # lesion: no reward-free play
        from step1.external import mu_story as MS
        from step1.external.mu_gut import Gut
        mem, gut, n = MS.StoryMemory(), Gut(bandwidth=0.5), 0
    motor = None
    if MM.MOTOR != "designed":                                         # how to do the verbs, learned in play
        from step1.external.mw_motor import Motor                     # (mw_motor)
        motor = Motor()
    rec = None
    if os.environ.get("MU_RECORD"):                                    # this life's experience, written down for
        from collections import defaultdict                            # its own world and hand models (mw_record)
        from step1.external.mw_record import Record
        rec = defaultdict(Record)
    if os.environ.get("MU_NO_PLAY") != "1":
        mem, gut, n = MM.grow(dev_train, seed=int(os.environ.get("MU_PLAY_SEED", "1000")), motor=motor, recorder=rec)
    mind = MM.MWMind(mem, gut, valence=valence); mind.motor = motor
    parent = None
    if os.environ.get("MU_PARENT"):                                    # a grown MU answers the child's calls
        from step1.external.mw_parent import MWParent                  # while it practises (mw_parent)
        pt = pickle.load(open(os.environ["MU_PARENT"], "rb")); pm, pg = pt[:2]
        pmotor = pt[3].get("motor") if len(pt) > 3 and isinstance(pt[3], dict) else None   # (its motor gut: mw_motor)
        parent = MWParent(pm, pg, motor=pmotor if os.environ.get("MU_PARENT_HOW", "1") == "1" else None)
    naming = os.environ.get("MU_NAMING") == "1"                        # the parent says "done!" (mw_done)
    ps = 0 if os.environ.get("MU_NO_PRACTICE") == "1" else \
        MM.practice(mind, dev_train, seed=int(os.environ.get("MU_PRACTICE_SEED", "2000")), parent=parent,
                    episodes=int(os.environ.get("MU_PRACTICE_EPISODES", "10")), naming=naming,   # (scarce: fewer)
                    recorder=rec)
    if rec is not None:
        os.makedirs(os.environ["MU_RECORD"], exist_ok=True)
        for task, r in rec.items():
            for n_obj, d in r.arrays().items():
                np.savez_compressed(os.path.join(os.environ["MU_RECORD"], f"{task}__{n_obj}obj.npz"), **d)
    if parent is not None:
        print(f"# the parent answered {parent.calls} calls, showed stories of {len(parent.shown)} tasks, "
              f"shared {parent.referred} felt instances and {parent.shown_how} felt ways", flush=True)
    pickle.dump((mind.memory, mind.gut, mind.felt_success, dict(done=mind.done, jumps=mind.jumps,
                                                                 own_explanations=mind.own_explanations,
                                                                 motor=mind.motor)), open(path, "wb"))
    return n, ps


_MODELS = None


_PLACES = None


def _init(path, models=None):
    global _MIND, _MODELS, _PLACES
    warnings.filterwarnings("ignore")
    _MIND = pickle.load(open(path, "rb"))
    if os.environ.get("MU_GOAL_PLACES"):                # what places are for, taught by the parent (mw_see)
        _PLACES = pickle.load(open(os.environ["MU_GOAL_PLACES"], "rb"))
    if models:                                          # MU sees through its own learned models (ADR-E64)
        import torch
        torch.set_num_threads(1)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from eval_mw_learned import load_models
        _MODELS = load_models(models)


def mind_for_test(valence):
    """A fresh copy of the loaded mind, as it starts each goal of the meta-test."""
    from step1.external import mw_mind as MM
    mem, gut, felt_success = _MIND[:3]
    m = MM.MWMind(copy.deepcopy(mem), copy.deepcopy(gut), valence=valence, felt_success=felt_success)
    m.models = _MODELS; m.goal_places = _PLACES
    extra = _MIND[3] if len(_MIND) > 3 else {}
    extra = extra if isinstance(extra, dict) else {"done": extra}
    if os.environ.get("MU_DONE", "1") == "1":
        m.done = extra.get("done")                      # what "done" feels like, taught by the parent (mw_done)
    m.jumps = copy.deepcopy(extra.get("jumps"))         # the felt memory of its own jumps (mw_jump), if it has one
    m.motor = copy.deepcopy(extra.get("motor"))         # how it does its verbs, learned in play (mw_motor)
    who = os.environ.get("MU_EXPLAIN", "parent")         # where goals stood (mw_relate): shown by the parent, or
    m.explanations = (list(extra.get("explanations") or []) if who in ("parent", "both") else []) + \
        (list(extra.get("own_explanations") or []) if who in ("own", "both") else [])   # as MU understood them itself
    if os.environ.get("MU_JUMP_MEMORY", "1") == "0":
        m.jumps = None                                  # (lesion: jumps chosen in a fixed order, nothing remembered)
    return m


def meta_test(job):
    """One goal of one task, by the meta-test protocol. Returns the evaluation successes and the belief."""
    task, seed, valence = job
    from step1.external.mw_feel import Feel
    from step1.external.mw_pool import MWPool
    t0 = time.time(); m = mind_for_test(valence)
    pool = MWPool(1, task, seed=seed, goal_hidden=True); pool.reset([seed]); pool.hold_task(); feel = None
    won = felt_eps = 0                                  # (analysis only: adaptation episodes that met Meta-World's
    for e in range(10):                                 # success; MU is never told) and that felt like success
        O, _ = pool.reset([seed]); feel = feel or Feel(pool.layout.n_obj)
        out = m.live(pool, 0, feel, O[0], felt_reward=True); won += bool(out["success"]); felt_eps += bool(out["felt"])
    both = os.environ.get("MU_EVAL_BOTH", "0") == "1"   # (and MU's own way as before, from the same adaptation:
    if both:                                            # evaluated on a copy of the mind after it, OBS 5.213)
        u = pool.envs[0].unwrapped
        memo = {id(x): x for x in (_MODELS, _PLACES, pool, u, u.model, u.data) + tuple(pool.envs) if x is not None}
        m_own, feel_own = copy.deepcopy((m, feel), memo); feel_own.repeat_off = True
    perturb = float(os.environ.get("MU_PERTURB", "0"))     # the things moved before each evaluation episode, the
    moved = []                                             # goal kept (mw_perturb, OBS 5.217): the same moves for
                                                           # both ways of evaluating

    def start(e):
        O, _ = pool.reset([seed])
        if perturb > 0:
            from step1.external.mw_perturb import move_things
            O, mv = move_things(pool, 0, np.random.default_rng(1_000_003 * seed + 7919 * e + 17), perturb)
            moved.append(len(mv))
        return O
    ev = []
    for e in range(3):
        O = start(e); ev.append(bool(m.live(pool, 0, feel, O[0], felt_reward=False)["success"]))
    ev_own = []
    for e in range(3 if both else 0):
        O = start(e); ev_own.append(bool(m_own.live(pool, 0, feel_own, O[0], felt_reward=False)["success"]))
    u = pool.envs[0].unwrapped; target = u._target_pos.copy(); pool.close()

    def belief(feel):
        g = feel.guess()
        bel = (g[0], round(float(np.linalg.norm(g[1] - target)), 3)) if g else (None, -1.0)
        felt = round(float(max(feel.R)) if feel.R else 0.0, 2)   # the best reward felt in adaptation (10: success)
        ins = feel.insight                                 # what insight found: "-" no success to explain, "?n" n
        why = "-" if ins is None or ins.snap is None else \
            "?%d" % len(ins.log) if ins.confirmed is None else "%s%s" % (ins.confirmed[0], "" if ins.confirmed[1] is None
                                                                          else ins.confirmed[1])   # causes refuted
        imp = getattr(feel, "impasse", None)            # the jumps made: (episode, frame, what it did)
        jl = [(e_, f_, None if v_ is None else round(v_, 2)) for e_, f_, v_ in imp.log] if imp is not None else []
        df = np.array(getattr(feel, "done_felt", []) or [0.0])      # (analysis: how done the task felt)
        jl = jl + [("done", round(float(df.max()), 2), int((df >= 0.7).sum()), int((df >= 0.9).sum()))]
        rep = getattr(feel, "repeat", None) if not getattr(feel, "repeat_off", False) else None
        if rep is not None and rep.order:               # (what was done again: the episode's best moment, and
            best = rep.order[0][1]                      # each evaluation episode's option, R repeat or O own, and
            jl = jl + [("again", round(best["peak"], 2), best["t_peak"],   # whether it worked)
                        "".join(o[0].upper() + str(int(w_)) for o, w_ in rep.log))]
        if moved:                                       # (how many things the start moved, each evaluation)
            jl = jl + [("moved", moved[:3])]
        return bel + (felt, why, won, felt_eps, jl)
    return task, seed, ev, belief(feel), time.time() - t0, ev_own, belief(feel_own) if both else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goals", type=int, default=10)
    ap.add_argument("--first", type=int, default=0, help="the first goal's seed (goals first .. first+goals-1)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--mind", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--valence", default="progress")
    ap.add_argument("--tasks", default=",".join(DEV_TEST))
    ap.add_argument("--models", default=None, help="folder with objworld.pt and hand.pt: see through them, not the "
                                                   "simulator (real experiments, paid for, where they are unsure)")
    ap.add_argument("--train", default="dev", choices=["dev", "all"], help="the tasks MU plays and practises in")
    ap.add_argument("--build-only", action="store_true", help="only play and practise, and save the mind")
    ap.add_argument("--out-own", default=None, help="with MU_EVAL_BOTH=1: MU's own way as before (no repeat), from the "
                                                    "same adaptation, written here")
    ap.add_argument("--train-tasks", default=None, help="(rehearsal) play and practise only in these tasks")
    a = ap.parse_args()
    cfg = " ".join(f"{k}={os.environ[k]}" for k in SWITCHES if k in os.environ) or "defaults"
    out = open(a.out, "w"); say = lambda s: (print(s, flush=True), out.write(s + "\n"), out.flush())
    say(f"# configuration: {cfg}; valence {a.valence}; goals {a.first}..{a.first + a.goals - 1}; "
        f"seeing through {'learned models ' + a.models if a.models else 'the simulator'}")
    t0 = time.time()
    if not os.path.exists(a.mind):
        n, ps = build(a.mind, a.valence, a.train, a.train_tasks)
        say(f"# played {n} steps, practised {ps} steps in the {a.train} training tasks ({time.time() - t0:.0f} s)")
    if a.build_only:
        return
    tasks = a.tasks.split(",")
    jobs = [(t, s, a.valence) for t in tasks for s in range(a.first, a.first + a.goals)]
    res = {t: {} for t in tasks}; own = {t: {} for t in tasks}
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.mind, a.models)) as pool:
        for task, seed, ev, bel, dt, ev_own, bel_own in pool.imap_unordered(meta_test, jobs):
            res[task][seed] = (ev, bel)
            if bel_own is not None:
                own[task][seed] = (ev_own, bel_own)
    report(res, tasks, say, t0)
    if a.out_own and any(own[t] for t in tasks):
        out2 = open(a.out_own, "w"); say2 = lambda s: (out2.write(s + "\n"), out2.flush())
        say2(f"# configuration: {cfg} (MU's own way, from the same adaptation as {a.out}); valence {a.valence}; "
             f"goals {a.first}..{a.first + a.goals - 1}; seeing through "
             f"{'learned models ' + a.models if a.models else 'the simulator'}")
        report(own, tasks, say2, t0)


def report(res, tasks, say, t0):
    allv = []
    for t in tasks:
        v = [x for s in sorted(res[t]) for x in res[t][s][0]]; allv += v
        say(f"   {t:22s} evaluation {sum(v)}/{len(v)}; per goal {''.join(str(sum(res[t][s][0])) for s in sorted(res[t]))}; "
            f"believed (about, error m, best felt, insight, adaptation episodes met success, felt success, jumps): {[res[t][s][1] for s in sorted(res[t])]}")
    say(f"\n== dev-test, goals hidden: {sum(allv)}/{len(allv)} evaluation episodes = {np.mean(allv):.3f} "
        f"({time.time() - t0:.0f} s)")

if __name__ == "__main__":
    main()
