"""Checks for baseline_fair_eval.py (OBS 5.215), in seconds, with Meta-World's own code (no JAX needed):
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/check_baseline_fair_eval.py

1. Meta-World's evaluation() on a stand-in vector env whose goals' outcomes are known (ML45 test as RL2 and MAML-TRPO
   run it: 45 envs = 9 goals x 5 tasks): it reports far more than the per-goal success rate.
2. per_goal_evaluation on real ML45 test envs (short episodes): every goal gets exactly the episodes asked for, the
   original count is computed beside it, and the repeat does the recorded adaptation episode again exactly (the same
   rewards, step for step).
"""
import os, sys, json, tempfile, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import gymnasium as gym
import metaworld                                                    # noqa: F401 (registers the envs)
from metaworld.evaluation import evaluation
from metaworld.env_dict import ALL_V3_ENVIRONMENTS
import baseline_fair_eval as B

TASKS = ["bin-picking-v3", "box-close-v3", "door-lock-v3", "door-unlock-v3", "hand-insert-v3"]


class FakeVec:
    def __init__(self, solvable, per_task, success_len=150, horizon=500):
        self.num_envs = len(solvable); self.solvable = np.asarray(solvable); self.t = np.zeros(self.num_envs, int)
        self.cls = [ALL_V3_ENVIRONMENTS[TASKS[i // per_task]].__name__ for i in range(self.num_envs)]
        self.L, self.H = success_len, horizon
    def get_attr(self, name):
        return {"terminate_on_success": [False] * self.num_envs, "task_name": self.cls}[name]
    def call(self, *a, **k): pass
    def reset(self): self.t[:] = 0; return np.zeros((self.num_envs, 39)), {}
    def step(self, actions):
        self.t += 1
        term = self.solvable & (self.t == self.L); trunc = ~term & (self.t == self.H); done = term | trunc
        info = {"final_info": {"episode": {"r": np.where(done, 1.0, 0.0)}, "success": term.astype(float)}}
        self.t[done] = 0
        return np.zeros((self.num_envs, 39)), np.zeros(self.num_envs), term, trunc, info


class Still:
    def eval_action(self, obs): return np.zeros((len(obs), 4))
    def reset(self, mask): pass


rng = np.random.default_rng(0)
print("1. Meta-World's evaluation(), 9 goals per task, 3 episodes:")
for p in (0.1, 0.25, 0.5):
    true, rep = [], []
    for _ in range(100):
        solv = rng.random(45) < p; true.append(solv.mean()); rep.append(evaluation(Still(), FakeVec(solv, 9), 3)[0])
    print(f"   per-goal success {np.mean(true):.2f} -> reported {np.mean(rep):.2f}")
    assert np.mean(rep) > np.mean(true) + 0.15


class RandomAgent:                                                  # MetaLearningAgent: random tries, still in eval
    def __init__(self, n): self.rng = np.random.default_rng(1); self.n = n
    def init(self): pass
    def adapt_action(self, obs): return self.rng.uniform(-1, 1, (len(obs), 4)), {}
    def step(self, ts): pass
    def adapt(self): pass
    def reset(self, mask): pass
    def eval_action(self, obs): return np.zeros((len(obs), 4))


envs = gym.make_vec("Meta-World/ML45-test", vector_strategy="sync", meta_batch_size=5, total_tasks_per_cls=5,
                    max_episode_steps=40, seed=3)
B.LOG = os.path.join(tempfile.mkdtemp(), "log.jsonl")
agent = RandomAgent(5)
envs.call("toggle_sample_tasks_on_reset", False); envs.call("toggle_terminate_on_success", False)
envs.call("sample_tasks"); agent.init()
eps = B.adapt_and_record(agent, envs, 1, 3)
assert all(len(e) == 3 and len(e[0]["act"]) == 40 for e in eps), [len(e) for e in eps]
trace = [[] for _ in range(5)]
rep, how, _ = B.evaluate_per_goal(agent, envs, 2, eps, trace=trace)
for i in range(5):
    best = max(eps[i], key=lambda x: (x["peak"], -x["t_peak"]))
    L = len(trace[i]); assert np.allclose(trace[i], best["r"][:L]), (i, trace[i][:5], best["r"][:5])
print(f"2. {len(eps)} goals x 3 adaptation episodes recorded; the repeat did the best one again exactly "
      f"(rewards equal step for step, {sum(len(x) for x in trace)} steps); ways {how}")
res = B.per_goal_evaluation(agent, envs, num_evals=1, adaptation_steps=1, adaptation_episodes=3, evaluation_episodes=2)
lines = [json.loads(l) for l in open(B.LOG)]
g = lines[0]["goals"]
assert len(g) == 5 and all(len(x["own"]) == 2 and len(x["repeat"]) == 2 for x in g)
print(f"   per_goal_evaluation: returns {res[0]:.2f}; logged {len(g)} goals with own, repeat, met, peaks; "
      f"summary {lines[-1]['summary']}")
envs.close()
print("all checks passed")
