"""Coverage of ML45's 45 training tasks, goal hidden (meta-test protocol: task held, 10 adaptation episodes, 3 evaluation
episodes) and goal visible, after play in all 45 scenes (OBS 5.164). About 10 minutes on a CPU:
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/coverage_mw_mind.py
"""
import sys, copy, time, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
import numpy as np, metaworld.env_dict as ED
from step1.external import mw_mind as MM
from step1.external.mw_pool import MWPool
from step1.external.mw_feel import Feel
sys.path.insert(0, "scripts")
train = list(ED.ML45_V3["train"]); mem, gut, n = MM.grow(train); print(f"played in all {len(train)} ML45 training scenes ({n} steps)", flush=True)
def meta(task, seed):
    m = MM.MWMind(copy.deepcopy(mem), copy.deepcopy(gut)); pool = MWPool(1, task, seed=seed, goal_hidden=True); pool.reset([seed]); pool.hold_task(); feel = None; tried = []
    for e in range(10):
        O, _ = pool.reset([seed]); feel = feel or Feel(pool.layout.n_obj); o = m.live(pool, 0, feel, O[0], felt_reward=True); tried += o["tried"][:3]
    ev = []
    for e in range(3):
        O, _ = pool.reset([seed]); o = m.live(pool, 0, feel, O[0], felt_reward=False); ev.append(int(o["success"]))
    u = pool.envs[0].unwrapped; g = feel.guess(); err = float(np.linalg.norm(g[1] - u._target_pos)) if g else -1
    vis = MWPool(1, task, seed=seed); Ov, _ = vis.reset([seed]); ov = MM.MWMind(copy.deepcopy(mem), copy.deepcopy(gut)).attempt(vis, 0, Ov[0]); vis.close()
    return ev, (g[0] if g else None, round(err, 3)), int(ov["success"]), o["graph"], pool.close()
tot = []; vtot = []
for task in train:
    t0 = time.time()
    try:
        ev, bel, vis, graph, _ = meta(task, 0); tot += ev; vtot.append(vis)
        print(f"{task:28s} hidden {sum(ev)}/3  visible {vis}/1  belief {bel}  saw {'; '.join(graph)[:110]} ({time.time()-t0:.0f}s)", flush=True)
    except Exception as e:
        print(f"{task:28s} CRASH {repr(e)[:100]}", flush=True)
print(f"\nhidden {sum(tot)}/{len(tot)} = {np.mean(tot):.2f}; visible {sum(vtot)}/{len(vtot)} = {np.mean(vtot):.2f}")
