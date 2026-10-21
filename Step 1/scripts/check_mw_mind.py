"""The whole mind on Meta-World (mw_mind; math/19, ADR-E61), in the real simulator, under a minute on a CPU:
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/check_mw_mind.py

Here MU's thought experiments run in a copy of the simulator (on the box, in its learned models). Goals are visible.
Success is Meta-World's own, at any step of its 500. Task lists are Meta-World's own (metaworld.env_dict).
  structure  thought experiments read every scene alike across goals: drawers, windows, doors and buttons move along one
             axis and cannot be lifted, a lever moves along one axis; pucks, pegs and balls are free and can be lifted
  MT10       after reward-free play in one scene of each MT10 task, MU does each task on new goals
  transfer   a new mind plays only in ML10's ten training scenes. On ML10's five test tasks, never played, it sees the
             structure, recalls a story from another task, and acts: its first episodes, and all of them. Each test
             task starts from the mind as play left it, and learns only from its own episodes
  marker     an approach that got stuck in a situation is not the first one tried there the next time (somatic marker)
  hidden     goals from feel (mw_feel): with the goal hidden, by Meta-World's meta-test protocol (a task held; ten
             adaptation episodes with the reward felt, then three evaluation episodes without), MU finds where the goal is
             and what it is about: a puck's (pick-place), a drawer's (along its path), and reach's (the hand's; when MU is
             not sure, it carries the puck there, which brings the hand)
"""
from __future__ import annotations

import copy, os, sys, time, warnings
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("MU_END", "sim")    # these checks test the reasoning with the simulator's imagined end; the
                                          # honest end felt by touch is measured by dev_eval_mw.py (OBS 5.172)
import metaworld.env_dict as ED                                                  # noqa: E402
from step1.external import mw_mind as MM                                         # noqa: E402
from step1.external.mu_mind import MARK                                          # noqa: E402
from step1.external.mw_pool import MWPool                                        # noqa: E402

ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []; G = 4; t0 = time.time()
MT10 = list(ED.MT10_V3); TRAIN, TEST = list(ED.ML10_V3["train"]), list(ED.ML10_V3["test"])
FREE = {"reach-v3", "push-v3", "pick-place-v3", "peg-insert-side-v3", "sweep-v3", "basketball-v3", "shelf-place-v3",
        "sweep-into-v3"}


def run(mind, tasks, apart=False):
    """G episodes of each task, new goals each. apart: each task starts from a copy of the mind as it was (a test task
    learns from its own episodes only, as ML10's protocol has it); otherwise one life goes on through all tasks."""
    out = {}
    for task in tasks:
        m = MM.MWMind(copy.deepcopy(mind.memory), copy.deepcopy(mind.gut)) if apart else mind
        pool = MWPool(G, task); O, _ = pool.reset(range(G))
        out[task] = [m.attempt(pool, i, O[i]) for i in range(G)]; pool.close()
    return out


def kind_ok(task, g):
    if task in FREE:
        return g.has("free", 0) and g.has("liftable", 0)
    if task == "lever-pull-v3":
        return g.has("constrained", 0)
    return g.has("constrained", 0) and g.has("unliftable", 0)


# MT10
memory, gut, n_mt = MM.grow(MT10)
mt = run(MM.MWMind(memory, gut), MT10)
rate = {t: np.mean([o["success"] for o in v]) for t, v in mt.items()}
res_mt = ok(np.mean(list(rate.values())) >= 0.9,
            f"MT10: after {n_mt} steps of reward-free play, {sum(o['success'] for v in mt.values() for o in v)}/"
            f"{G * len(MT10)} goals; " + ", ".join(f"{t[:-3]} {r:.2f}" for t, r in rate.items()))

# transfer
memory, gut, n_tr = MM.grow(TRAIN); mind = MM.MWMind(memory, gut)
tr = run(mind, TEST, apart=True)
first = {t: v[0] for t, v in tr.items()}; rate = {t: np.mean([o["success"] for o in v]) for t, v in tr.items()}
res_tr = ok(np.mean(list(rate.values())) >= 0.75 and sum(o["success"] for o in first.values()) >= 4,
            f"transfer: after play only in ML10's training scenes ({n_tr} steps), the five test tasks, never played: "
            f"first episodes {sum(o['success'] for o in first.values())}/5, all {sum(o['success'] for v in tr.values() for o in v)}/"
            f"{G * len(TEST)}; " + ", ".join(f"{t[:-3]} {r:.2f}" for t, r in rate.items()))
for t, o in first.items():
    print(f"     {t:16s} first episode: {'success at step ' + str(o['first']) if o['success'] else 'failed'}; tried "
          f"{o['tried']}, from the story of '{o['analog']}'; saw: {'; '.join(o['graph'])}")

# structure (every scene MU acted in)
bad = [(t, o["graph"]) for d in (mt, tr) for t, v in d.items() for o in v if not kind_ok(t, o["scene"])]
res.append(ok(not bad, f"structure: {sum(len(v) for d in (mt, tr) for v in d.values()) - len(bad)}/"
              f"{sum(len(v) for d in (mt, tr) for v in d.values())} scenes read as expected" +
              (f"; misread: {bad[:3]}" if bad else "")))
res += [res_mt, res_tr]

# marker: in a never-played lever scene, the approach MU would take first gets stuck once; then it comes last
m = MM.MWMind(copy.deepcopy(memory), copy.deepcopy(gut))
pool = MWPool(1, "lever-pull-v3", seed=50); O, _ = pool.reset([50]); u = pool.envs[0].unwrapped
g = MM.probe_world(pool, 0); P = MM._pos(u, 0); D = O[0, 36:39] - P; w = MM.way(D / np.linalg.norm(D), P, pool.body)
before = [c[1].info["verb"] for c in m.candidates(g, 0, w)]
m.gut.write(MM.felt(g, 0, w, before[0]), -1.0, MARK)
after = [c[1].info["verb"] for c in m.candidates(g, 0, w)]; pool.close()
res.append(ok(after[0] != before[0] and after[-1] == before[0],
              f"marker: MU would first {before[0]} (order {before}); once that got stuck, it comes last ({after})"))

# hidden: goals from feel, after play in the ML10 training scenes (memory and gut from the transfer check)
from step1.external.mw_feel import Feel                                            # noqa: E402
hid = {}
for task in ("reach-v3", "pick-place-v3", "drawer-open-v3"):
    m = MM.MWMind(copy.deepcopy(memory), copy.deepcopy(gut))
    pool = MWPool(1, task, seed=7, goal_hidden=True); pool.reset([7]); pool.hold_task(); feel = None
    for e in range(10):
        O, _ = pool.reset([7]); feel = feel or Feel(pool.layout.n_obj); m.live(pool, 0, feel, O[0], felt_reward=True)
    ev = []
    for e in range(3):
        O, _ = pool.reset([7]); ev.append(m.live(pool, 0, feel, O[0], felt_reward=False)["success"])
    hid[task] = (sum(ev), feel.about()); pool.close()
res.append(ok(sum(v for v, _ in hid.values()) >= 7 and hid["reach-v3"][1] in ("hand", None) and hid["pick-place-v3"][1] == 0,
              "hidden: the goal hidden, after ten adaptation episodes MU succeeds in " +
              ", ".join(f"{t[:-3]} {v}/3 (about {a})" for t, (v, a) in hid.items())))

print(f"\n{sum(res)} of {len(res)} checks pass ({time.time() - t0:.0f} s)")
sys.exit(0 if all(res) else 1)
