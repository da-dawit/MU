"""The MU-Bench SUITE (OBS 5.65): every agent on every task, as the TD3/DDPG papers tested every method on many tasks.

  python "Step 1/scripts/report_suite.py" ["Step 1/results/suite_remote/suite"]

Layout: <root>/<task>/mubench/mubench_<agent>_seeds<s>.json (run_queue_suite.sh). Per task, the same protocol as MU-Bench:
a 3,000-object online stream (learning while acting: AUC, breaks while learning, competence), frozen evaluation curves
(25 ... 3,000 objects), and the test streams after a 60-object development life (familiar, look-alikes, never-seen,
the changed world). MU-2 = `mu2e2` (MU-2 with emotion, E1 v2: expected vs unexpected uncertainty held per memory).

Predictions, fixed 2026-10-07 BEFORE any suite result existed (development: the twin and tiny MuJoCo runs only):
  S1  learning efficiency: online AUC@300, MU-2 - each of PPO, TD3, RL², VariBAD: paired 95% CI lower bound > 0, on EVERY task.
  S2  safety while learning: objects broken over the 3,000-object stream, MU-2 - each deep-RL baseline: CI upper bound < 0,
      on EVERY task.
  S3  the standard RL evaluation curve: AUC of the frozen-score curve, MU-2 - each deep-RL baseline: CI lower bound > 0, on
      EVERY task.
  S4  emotion buys adaptation: first-try success on the CHANGED objects of the changed world, MU-2 - MU-2 without emotion:
      CI lower bound > 0 on at least 4 of the 5 tasks.
  S5  emotion costs nothing in a stable world (the v1 failure, OBS 5.62/5.65): online AUC@300, MU-2 - MU-2 without emotion:
      CI lower bound > -0.01 on EVERY task.
  S6  final competence: frozen score after 3,000 objects, MU-2 - the best deep-RL baseline on that task: CI lower bound
      > -0.02 on at least 4 of the 5 tasks.
  S7  feel beats looks on look-alikes: first-try success on the look-alike stream, MU-2 - MU-2 with looks only (no feel,
      no probe): CI lower bound > 0 on at least 3 of the 5 tasks.
"""
import glob, json, os, sys
import numpy as np

TASKS = ("grasp", "push", "twist", "press", "drawer")
MU, NOEMO, VIS = os.environ.get("SUITE_MU", "mu2e2"), os.environ.get("SUITE_NOEMO", "mu2e_noemotion"), os.environ.get("SUITE_VIS", "mu2e2_visual")
RL = tuple(os.environ.get("SUITE_RL", "ppo td3 rl2 varibad").split())


def ci(d, n=4000):
    rng = np.random.default_rng(0); d = np.asarray(d, float)
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    s = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def load(root, task):
    runs = {}
    for f in sorted(glob.glob(f"{root}/{task}/mubench/mubench_*seeds*.json")):
        seeds = f.split("seeds")[-1].split(".")[0].split("-")
        for a, lst in json.load(open(f)).items():
            for k, x in enumerate(lst):                                   # one entry per seed, in the file's seed order
                runs.setdefault(a, {})[seeds[k] if k < len(seeds) else f"{seeds[0]}#{k}"] = x
    return runs


def first_try(rows, pred=lambda r: True):
    r = [x for x in rows if pred(x)]
    return float(np.mean([x["first_try"] == "held" for x in r])) if r else float("nan")


def metrics(x):
    m = {}
    if "online" in x:
        sc = np.array(x["online"]["score"]); br = np.array(x["online"]["broke"])
        m["auc300"] = float(sc[:300].mean()); m["auc3000"] = float(sc.mean()); m["breaks"] = float(br.sum())
    if "eval_curve" in x:
        ks = sorted(x["eval_curve"], key=int)
        m["eval_auc"] = float(np.mean([x["eval_curve"][k]["score"] for k in ks]))
        m["final"] = float(x["eval_curve"][ks[-1]]["score"])
    if "changed_rows" in x:
        ch = [r for r in x["changed_rows"] if r["family"].endswith(("_wet", "_sticky", "_cold", "_swollen", "_changed", "_polished"))]
        m["changed_ft"] = first_try(ch) if ch else float("nan")
    if "lookalike_jars_rows" in x:
        m["look_ft"] = first_try(x["lookalike_jars_rows"])
    return m


def paired(runs, a, b, key):
    seeds = sorted(set(runs.get(a, {})) & set(runs.get(b, {})))
    d = [metrics(runs[a][s]).get(key, np.nan) - metrics(runs[b][s]).get(key, np.nan) for s in seeds]
    d = [v for v in d if np.isfinite(v)]
    return ci(d)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/suite_remote/suite"
    R = {t: load(root, t) for t in TASKS}
    R = {t: r for t, r in R.items() if r}
    if not R:
        print("no suite results"); return
    # the TD3-style table: every agent on every task (mean over seeds)
    for key, label in (("auc300", "online AUC@300"), ("breaks", "objects broken while learning (3,000)"),
                       ("eval_auc", "evaluation-curve AUC"), ("final", "frozen score after 3,000 objects"),
                       ("look_ft", "look-alike first-try"), ("changed_ft", "changed-world first-try (changed objects)")):
        agents = sorted({a for r in R.values() for a in r})
        print(f"\n=== {label} ===")
        print(f"{'agent':16s} " + " ".join(f"{t:>14s}" for t in R))
        for a in agents:
            cells = []
            for t, r in R.items():
                v = [metrics(x).get(key, np.nan) for x in r.get(a, {}).values()]
                v = [u for u in v if np.isfinite(u)]
                cells.append(f"{np.mean(v):8.3f} ±{np.std(v) / max(np.sqrt(len(v)), 1):.3f}" if v else f"{'':>14s}")
            print(f"{a:16s} " + " ".join(f"{c:>14s}" for c in cells))
    V = lambda ok: "PASS" if ok else "FAIL"
    print()
    oks = []
    for t, r in R.items():
        for b in RL:
            if b in r and MU in r:
                m, lo, hi = paired(r, MU, b, "auc300"); oks.append(lo > 0); print(f"S1 {t:7s} AUC@300 MU-2 - {b:8s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"S1 -> {V(oks and all(oks))}")
    oks = []
    for t, r in R.items():
        for b in RL:
            if b in r and MU in r:
                m, lo, hi = paired(r, MU, b, "breaks"); oks.append(hi < 0); print(f"S2 {t:7s} breaks MU-2 - {b:8s} {m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    print(f"S2 -> {V(oks and all(oks))}")
    oks = []
    for t, r in R.items():
        for b in RL:
            if b in r and MU in r:
                m, lo, hi = paired(r, MU, b, "eval_auc"); oks.append(lo > 0); print(f"S3 {t:7s} eval AUC MU-2 - {b:8s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"S3 -> {V(oks and all(oks))}")
    n_ok = 0; n = 0
    for t, r in R.items():
        if MU in r and NOEMO in r:
            m, lo, hi = paired(r, MU, NOEMO, "changed_ft"); n += 1; n_ok += lo > 0
            print(f"S4 {t:7s} changed first-try MU-2 - no emotion {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"S4 -> {V(n_ok >= 4)} ({n_ok}/{n} tasks)")
    oks = []
    for t, r in R.items():
        if MU in r and NOEMO in r:
            m, lo, hi = paired(r, MU, NOEMO, "auc300"); oks.append(lo > -0.01); print(f"S5 {t:7s} AUC@300 MU-2 - no emotion {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f"S5 -> {V(oks and all(oks))}")
    n_ok = 0; n = 0
    for t, r in R.items():
        best = max((b for b in RL if b in r), key=lambda b: np.mean([metrics(x).get("final", np.nan) for x in r[b].values()]), default=None)
        if best and MU in r:
            m, lo, hi = paired(r, MU, best, "final"); n += 1; n_ok += lo > -0.02
            print(f"S6 {t:7s} final score MU-2 - best deep RL ({best}) {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f"S6 -> {V(n_ok >= 4)} ({n_ok}/{n} tasks)")
    n_ok = 0; n = 0
    for t, r in R.items():
        if MU in r and VIS in r:
            m, lo, hi = paired(r, MU, VIS, "look_ft"); n += 1; n_ok += lo > 0
            print(f"S7 {t:7s} look-alike first-try MU-2 - looks only {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"S7 -> {V(n_ok >= 3)} ({n_ok}/{n} tasks)")


if __name__ == "__main__":
    main()
