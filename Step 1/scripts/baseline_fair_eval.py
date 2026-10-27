"""The published meta-RL baselines on ML45, counted per goal and with MU's repeat (OBS 5.215). MU is Dawit Chun's idea.

Runs inside metaworld-algorithms' own environment (their code, commit e6a4738, and their Meta-World), from its root:
  python <Step 1>/scripts/baseline_fair_eval.py --algo rl2 --log out.jsonl -- --seed 1 --data-dir D --evaluation-frequency N
    (after "--": the arguments of their example script, examples/meta_learning/<algo>_ml45.py)

Without editing their code it replaces Meta-World's meta-test (metaworld.evaluation.metalearning_evaluation, as their
env config calls it) with per_goal_evaluation, then runs their example script as __main__. per_goal_evaluation is
Meta-World's meta-test with three changes, each logged per goal to --log (JSON lines):
  1. Per goal. Meta-World's evaluation() steps all of a task's goals (vector envs) together and counts the first
     evaluation_episodes episodes to *finish* per task. Evaluation episodes end at success, so successes finish first:
     with nine goals per task (RL2 and MAML-TRPO's meta batch of 45 over five test tasks) a task scores as if its
     easiest goal were all its goals (checked with known outcomes: per-goal 0.10 is reported as 0.36, 0.26 as 0.70;
     scripts/check_baseline_fair_eval.py). Here every goal is evaluated on exactly evaluation_episodes episodes, all
     counted, as MU is. The original count is computed from the same episodes and logged beside it.
  2. Every adaptation episode is recorded per goal: its actions, the hand's place before each step, its rewards, and
     whether Meta-World's success was met (never shown to the agent).
  3. A second evaluation from the same adapted agent, with MU's repeat (step1/external/mw_repeat.py): first the
     adaptation episode whose best moment felt best (highest reward; the earliest such moment first) is done again,
     the hand pulled toward its old path; if that episode ends without success, the agent's own policy acts in the
     episodes after; a repeat that worked is repeated.
The training loop gets the per-goal success of the agent's own evaluation (1), so their logs and W&B show it.
MAML-TRPO's adapt is also patched as before (rnn_states and valids dropped: their evaluation crashed on them).
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import time

import numpy as np

GAIN, STEP = 0.5, 0.01              # MU's repeat: the hand pulled back to its old path (mw_repeat.GAIN, STEP)
LOG = None                          # where each evaluation's per-goal record goes (JSON lines)
EVAL_INDEX = [0]


def _task_names(envs):
    from metaworld.env_dict import ALL_V3_ENVIRONMENTS
    by_cls = {v.__name__: k for k, v in ALL_V3_ENVIRONMENTS.items()}
    return [by_cls[t] for t in envs.get_attr("task_name")]


def _final(infos, key, i, default=0.0):
    fi = infos.get("final_info")
    if isinstance(fi, dict) and key in fi:
        return float(np.asarray(fi[key])[i])
    if isinstance(fi, (list, tuple)) and fi[i] is not None and key in fi[i]:
        return float(fi[i][key])
    return default


def _now(infos, key, i, default=0.0):
    v = infos.get(key)
    if v is None:
        return default
    m = infos.get("_" + key)
    if m is not None and not bool(np.asarray(m)[i]):
        return default
    return float(np.asarray(v)[i])


def adapt_and_record(agent, envs, adaptation_steps, adaptation_episodes):
    """Meta-World's adaptation, unchanged for the agent; each episode of each goal recorded."""
    n = envs.num_envs
    eps = [[] for _ in range(n)]
    for _ in range(adaptation_steps):
        obs, _ = envs.reset()
        done_n = np.zeros(n, dtype=np.int64)
        cur = [dict(act=[], hand=[], r=[], s=0.0) for _ in range(n)]
        from metaworld.evaluation import Timestep
        while not (done_n >= adaptation_episodes).all():
            actions, aux = agent.adapt_action(obs)
            nxt, rewards, term, trunc, infos = envs.step(actions)
            agent.step(Timestep(obs, actions, rewards, term, trunc, aux))
            done = np.logical_or(term, trunc)
            for i in range(n):
                c = cur[i]
                c["act"].append(np.array(actions[i], copy=True)); c["hand"].append(np.asarray(obs[i, 0:3], float))   # (the exact
                                                                         # action: its dtype too)
                c["r"].append(float(rewards[i]))
                c["s"] = max(c["s"], _final(infos, "success", i) if done[i] else _now(infos, "success", i))
                if done[i]:
                    if done_n[i] < adaptation_episodes:
                        R = np.asarray(c["r"])
                        eps[i].append(dict(act=np.stack(c["act"]), hand=np.stack(c["hand"]), r=R, peak=float(R.max()),
                                           t_peak=int(R.argmax()), success=bool(c["s"] > 0)))
                    cur[i] = dict(act=[], hand=[], r=[], s=0.0)
            done_n += done
            obs = nxt
        agent.adapt()
    return eps


def evaluate_per_goal(agent, envs, episodes, eps=None, trace=None):
    """Every goal evaluated on exactly `episodes` episodes, all counted. With eps (the recorded adaptation episodes),
    MU's repeat first. Returns per goal: successes per episode, which way each was done, and the finishing order (for
    Meta-World's own count)."""
    n = envs.num_envs
    envs.call("toggle_terminate_on_success", True)
    obs, _ = envs.reset()
    agent.reset(np.ones(n, dtype=np.bool_))
    best = [max(e, key=lambda x: (x["peak"], -x["t_peak"])) if e else None for e in (eps or [[]] * n)]
    mode = ["repeat" if b is not None and eps is not None else "own" for b in best]
    t = np.zeros(n, dtype=np.int64)
    res = [[] for _ in range(n)]; how = [[] for _ in range(n)]; order = []; step = 0
    while min(len(r) for r in res) < episodes:
        actions = np.array(agent.eval_action(obs), copy=True)
        if any(m == "repeat" for m in mode):                  # the recorded actions' own dtype: Meta-World's physics
            actions = actions.astype(next(b["act"].dtype for b in best if b is not None), copy=False)   # computes in it
        for i in range(n):
            if mode[i] == "repeat" and t[i] < len(best[i]["act"]):
                a = best[i]["act"][t[i]].copy()
                a[:3] = np.clip(a[:3] + GAIN * (best[i]["hand"][t[i]] - obs[i, 0:3]) / STEP, -1.0, 1.0)
                actions[i] = a
        obs, rew, term, trunc, infos = envs.step(actions)
        step += 1; t += 1
        if trace is not None:                                # (checks: each goal's first episode's rewards)
            for i in range(n):
                if not res[i]:
                    trace[i].append(float(rew[i]))
        done = np.logical_or(term, trunc)
        for i in np.flatnonzero(done):
            s = _final(infos, "success", i) > 0
            if len(res[i]) < episodes:
                res[i].append(bool(s)); how[i].append(mode[i]); order.append((step, i, bool(s)))
            if mode[i] == "repeat" and not s:
                mode[i] = "own"                      # a repeat that did not work is not repeated
            t[i] = 0
        agent.reset(done)
    return res, how, order


def per_goal_evaluation(agent, eval_envs, num_evals=10, adaptation_steps=1, adaptation_episodes=10,
                        evaluation_episodes=3):
    """Meta-World's metalearning_evaluation, per goal, with the repeat beside it (see the module's docstring)."""
    eval_envs.call("toggle_sample_tasks_on_reset", False)
    eval_envs.call("toggle_terminate_on_success", False)
    names = _task_names(eval_envs); tasks = sorted(set(names))
    own_all, rep_all, orig_all, met_all = [], [], [], []
    by_task = {k: [] for k in tasks}
    t0 = time.time()
    for it in range(num_evals):
        eval_envs.call("sample_tasks")
        agent.init()
        eps = adapt_and_record(agent, eval_envs, adaptation_steps, adaptation_episodes)
        own, _, order = evaluate_per_goal(agent, eval_envs, evaluation_episodes)
        rep, how, _ = evaluate_per_goal(agent, eval_envs, evaluation_episodes, eps)
        eval_envs.call("toggle_terminate_on_success", False)
        first = {k: [] for k in tasks}                        # Meta-World's own count: the first episodes to finish
        for _, i, s in order:
            if len(first[names[i]]) < evaluation_episodes:
                first[names[i]].append(s)
        rec = dict(eval=EVAL_INDEX[0], iteration=it, goals=[])
        for i in range(eval_envs.num_envs):
            met = any(e["success"] for e in eps[i]); b = max(eps[i], key=lambda x: (x["peak"], -x["t_peak"]))
            rec["goals"].append(dict(task=names[i], env=i, own=own[i], repeat=rep[i], how=how[i], met=met,
                                     met_episodes=int(sum(e["success"] for e in eps[i])),
                                     best_peak=round(b["peak"], 3), best_success=b["success"],
                                     peaks=[round(e["peak"], 3) for e in eps[i]]))
            own_all.append(np.mean(own[i])); rep_all.append(np.mean(rep[i])); met_all.append(met)
            by_task[names[i]].append(np.mean(own[i]))
        rec["original_count"] = {k: float(np.mean(v)) for k, v in first.items()}
        orig_all.append(np.mean([np.mean(v) for v in first.values()]))
        if LOG:
            with open(LOG, "a") as f:
                f.write(json.dumps(rec) + "\n")
    summary = dict(eval=EVAL_INDEX[0], per_goal_own=float(np.mean(own_all)), per_goal_repeat=float(np.mean(rep_all)),
                   met_in_adaptation=float(np.mean(met_all)), original_count=float(np.mean(orig_all)),
                   goals=len(own_all), seconds=round(time.time() - t0, 1))
    print("per-goal evaluation:", json.dumps(summary), flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(json.dumps(dict(summary=summary)) + "\n")
    EVAL_INDEX[0] += 1
    task_rates = {k: float(np.mean(v)) for k, v in by_task.items()}
    return summary["per_goal_own"], 0.0, task_rates


def patch_maml():
    """MAML-TRPO's evaluation crashed on rnn_states and valids it does not use (OBS 5.20x): dropped, as before."""
    from metaworld_algorithms.rl.algorithms import mamltrpo as MT
    W = MT.MAMLTRPO.MAMLTRPOWrapped

    def adapt(self) -> None:
        rollouts = MT.Rollout.from_list(self._buffer)
        rollouts = rollouts._replace(rnn_states=None, valids=None)
        rollouts = MT.dones_to_episode_starts(rollouts)
        rollouts = self._current_agent.compute_advantages(rollouts)
        self._current_agent = self._current_agent.adapt(rollouts)
        self._buffer.clear()
    W.adapt = adapt


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["rl2", "maml_trpo"])
    ap.add_argument("--log", required=True)
    ap.add_argument("--examples", default="examples/meta_learning")
    a, rest = ap.parse_known_args()
    rest = [x for x in rest if x != "--"]
    LOG = os.path.abspath(a.log)
    import metaworld_algorithms.envs.metaworld as ENV
    ENV.metalearning_evaluation = per_goal_evaluation          # (what their env config calls)
    if a.algo == "maml_trpo":
        patch_maml()
    script = os.path.join(a.examples, f"{a.algo}_ml45.py")
    sys.argv = [script] + rest
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
