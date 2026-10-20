"""Controls for the whole mind on Meta-World (OBS 5.161), with the code frozen, a few minutes on a CPU:
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/control_mw_mind.py verbs    # MT10 and ML10's test tasks
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/control_mw_mind.py ml45     # ML45's test tasks (see below)
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/control_mw_mind.py dev      # the development split (below)
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/control_mw_mind.py dev-hidden   # ... with the goal hidden (meta-test)
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/control_mw_mind.py dev-practised   # ... after practising dev-train

For every episode: which of MU's verbs succeed alone from the reset (one try, felt events end it), against MU's first
choice. That separates what analogy chooses from what persistence (felt failure, a change of approach) recovers:
  MU succeeds | MU's first choice works | a random first choice works | the best single verb, always | some verb works.
ML45's test tasks are for the final evaluation. They were run once on 2026-10-20; development uses splits of ML45's
training tasks from then on: DEV_TEST, ten of them drawn by seed before any were looked at, never played in.
"""
import os, sys, copy, time, warnings, traceback; warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
import numpy as np, metaworld.env_dict as ED
from step1.external import mw_mind as MM
from step1.external import mw_objects as MO
from step1.external.mw_grammar import Executor
from step1.external.mw_pool import MWPool
G = 4; SEEDS = int(os.environ.get("MU_SEEDS", "2")); mode = sys.argv[1]; t0 = time.time()

def alone(task, verb):
    """Each goal: does this verb's sentence alone, from the reset, succeed (one try, felt events end it)?"""
    pool = MWPool(G, task); O, _ = pool.reset(range(G)); out = []
    for i in range(G):
        u = pool.envs[i].unwrapped; n = pool.layout.n_obj
        P = np.asarray(u._get_pos_objects())[:3 * n].reshape(n, 3); k = int(np.argmin(np.linalg.norm(P - O[i, 36:39], axis=1)))
        ex = Executor(MM.VERBS[verb], {"target": k}); S = {kk: v[None] for kk, v in pool.sense_one(i).items()}; Oi = O[i:i + 1]; won = False
        for t in range(500):
            A = ex.act(MO.objects(Oi, S, n_obj=n), S); Oi, R, d, info, S = pool.step_one(i, A[0])
            if info["success"] > 0: won = True; break
            if ex.done[0] or ex.stuck[0]: break
        out.append(won)
    pool.close(); return out

def mu(memory, gut, tasks):
    res = {}
    for task in tasks:
        try:
            m = MM.MWMind(copy.deepcopy(memory), copy.deepcopy(gut)); pool = MWPool(G, task); O, _ = pool.reset(range(G))
            res[task] = [m.attempt(pool, i, O[i]) for i in range(G)]; pool.close()
        except Exception as e:
            print("CRASH", task, repr(e)); traceback.print_exc(limit=2); res[task] = None
    return res

def compare(name, tasks, memory, gut):
    R = mu(memory, gut, tasks); rows = []
    for task in tasks:
        if R[task] is None: continue
        tab = {v: alone(task, v) for v in MM.VERBS}
        for i, o in enumerate(R[task]):
            works = [v for v in MM.VERBS if tab[v][i]]
            rows.append(dict(task=task, i=i, works=works, first=o["tried"][0] if o["tried"] else None, mu_ok=o["success"],
                             first_ok=o["success"] and len(o["tried"]) == 1, steps=o["first"]))
    n = len(rows)
    any_ = np.mean([len(r["works"]) > 0 for r in rows]); rnd = np.mean([len(r["works"]) / 3 for r in rows])
    best = max(MM.VERBS, key=lambda v: np.mean([v in r["works"] for r in rows]))
    print(f"\n== {name}: {n} episodes")
    print(f"  MU succeeds:                         {np.mean([r['mu_ok'] for r in rows]):.2f}")
    print(f"  MU's FIRST choice works:             {np.mean([r['first'] in r['works'] for r in rows]):.2f}")
    print(f"  a random first choice works (exp.):  {rnd:.2f}")
    print(f"  best single fixed verb ({best}):     {np.mean([best in r['works'] for r in rows]):.2f}")
    print(f"  some verb works (ceiling of trying): {any_:.2f}")
    solv = [r for r in rows if r["works"]]
    if solv:
        print(f"  when some verb works ({len(solv)} episodes): MU's first choice {np.mean([r['first'] in r['works'] for r in solv]):.2f}, "
              f"random {np.mean([len(r['works']) / 3 for r in solv]):.2f}, always {best} {np.mean([best in r['works'] for r in solv]):.2f}")
    for task in tasks:
        rr = [r for r in rows if r["task"] == task]
        if rr: print(f"   {task:26s} works/goal {[len(r['works']) for r in rr]}  MU first {[r['first'] for r in rr]}  first ok {[int(r['first'] in r['works']) for r in rr]}  MU ok {[int(r['mu_ok']) for r in rr]}")

DEV_TEST = ['assembly-v3', 'button-press-v3', 'button-press-wall-v3', 'disassemble-v3', 'faucet-open-v3', 'hammer-v3',
            'handle-pull-side-v3', 'pick-out-of-hole-v3', 'pick-place-wall-v3', 'stick-push-v3']   # drawn 2026-10-20, seed 2026
def meta_test(mem, gut, task, seed, adapt=10, evals=3, valence="progress", felt_success=None):
    """Meta-World's meta-test protocol, goal hidden: a task drawn and held; ten adaptation episodes with the reward felt,
    then three evaluation episodes without it. Returns the evaluation successes, and what MU believed (who, error m)."""
    from step1.external.mw_feel import Feel
    m = MM.MWMind(copy.deepcopy(mem), copy.deepcopy(gut), valence=valence, felt_success=felt_success)
    pool = MWPool(1, task, seed=seed, goal_hidden=True); pool.reset([seed]); pool.hold_task(); feel = None
    for e in range(adapt):
        O, _ = pool.reset([seed]); feel = feel or Feel(pool.layout.n_obj); m.live(pool, 0, feel, O[0], felt_reward=True)
    ev = []
    for e in range(evals):
        O, _ = pool.reset([seed]); ev.append(bool(m.live(pool, 0, feel, O[0], felt_reward=False)["success"]))
    u = pool.envs[0].unwrapped; g = feel.guess(); pool.close()
    return ev, (g[0], float(np.linalg.norm(g[1] - u._target_pos))) if g else (None, -1.0)


if mode == "dev-hidden":             # the development split with the goal hidden, by Meta-World's meta-test protocol
    dev_train = [t for t in ED.ML45_V3["train"] if t not in DEV_TEST]
    mem, gut, n = MM.grow(dev_train); print(f"played in {len(dev_train)} scenes ({n} steps); goals hidden")
    allv = []
    for task in DEV_TEST:
        res = [meta_test(mem, gut, task, s) for s in range(SEEDS)]
        v = [x for ev, _ in res for x in ev]; allv += v
        print(f"   {task:22s} evaluation {sum(v)}/{len(v)}; believed (about, error m): {[(w, round(e, 3)) for _, (w, e) in res]}")
    print(f"\n== dev-test, goals hidden: {sum(allv)}/{len(allv)} evaluation episodes = {np.mean(allv):.2f}")
elif mode == "dev-practised":        # the same, after MU has also practised the dev-train tasks (goal hidden, reward felt)
    dev_train = [t for t in ED.ML45_V3["train"] if t not in DEV_TEST]
    valence = sys.argv[2] if len(sys.argv) > 2 else "progress"
    mem, gut, n = MM.grow(dev_train); mind = MM.MWMind(mem, gut, valence=valence); ps = MM.practice(mind, dev_train)
    print(f"played in {len(dev_train)} scenes ({n} steps), practised them ({ps} steps); goals hidden")
    allv = []
    for task in DEV_TEST:
        res = [meta_test(mind.memory, mind.gut, task, s, valence=valence, felt_success=mind.felt_success)
               for s in range(SEEDS)]
        v = [x for ev, _ in res for x in ev]; allv += v
        print(f"   {task:22s} evaluation {sum(v)}/{len(v)}; believed (about, error m): {[(w, round(e, 3)) for _, (w, e) in res]}")
    print(f"\n== dev-test, practised ({valence}), goals hidden: {sum(allv)}/{len(allv)} evaluation episodes = {np.mean(allv):.2f}")
elif mode == "dev":                  # play in ML45's training tasks but the dev-test ones; test on those, never played
    dev_train = [t for t in ED.ML45_V3["train"] if t not in DEV_TEST]
    mem, gut, n = MM.grow(dev_train); print(f"played in {len(dev_train)} scenes ({n} steps)")
    compare("dev-test (10 of ML45's training tasks, never played)", DEV_TEST, mem, gut)
    R = mu(mem, gut, DEV_TEST)
    for task, v in R.items():
        if v: print(f"   {task:22s} MU {sum(o['success'] for o in v)}/{G}; first ep tried {v[0]['tried']} from '{v[0]['analog']}'; saw {v[0]['graph']}")
elif mode == "verbs":
    mem, gut, _ = MM.grow(list(ED.MT10_V3)); compare("MT10 (play in one scene of each)", list(ED.MT10_V3), mem, gut)
    mem, gut, _ = MM.grow(list(ED.ML10_V3["train"])); compare("ML10 test (play in ML10 train only)", list(ED.ML10_V3["test"]), mem, gut)
else:
    train = list(ED.ML45_V3["train"]); test = list(ED.ML45_V3["test"]); print("ML45 test:", test)
    mem = gut = None; skipped = []; n_play = 0
    for task in train:
        try:
            mem, gut, n = MM.grow([task], memory=mem, gut=gut); n_play += n
        except Exception as e:
            skipped.append((task, repr(e)[:80]))
    print(f"played {len(train) - len(skipped)} of {len(train)} training scenes ({n_play} steps); skipped: {skipped}")
    compare("ML45 test, held out (play in ML45 train only)", test, mem, gut)
    R = mu(mem, gut, test)
    for task, v in R.items():
        if v: print(f"   {task:22s} MU {sum(o['success'] for o in v)}/{G}; first ep tried {v[0]['tried']} from '{v[0]['analog']}'; saw {v[0]['graph']}")
print(f"\n({time.time() - t0:.0f} s)")
