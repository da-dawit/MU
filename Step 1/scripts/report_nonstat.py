"""The CHANGING WORLD (OBS 5.69): every agent lives a 3,000-object stream in which the world switches every 500 objects
between the ordinary world and the task's changed world (wet / sticky / cold / swollen — each task's own change(), fixed
before this test), starting ordinary: changes INTO the changed world at objects 500, 1500, 2500 and BACK at 1000, 2000.
The RL agents train on this same stream (their weights must follow the changes). Fresh seeds 170-179.

  python "Step 1/scripts/report_nonstat.py" ["Step 1/results/nonstat_remote/nonstat"]

Predictions, fixed 2026-10-08 BEFORE any changing-world result (MU-2 = mu2e5; the dev evidence: OBS 5.68's 40-object
changed stream, where emotion gave +0.04 to +0.06 score per changed object on four tasks and -0.03 on push):
  N1  emotion buys performance: online AUC over the changing stream, MU-2 - MU-2 without emotion: paired 95% CI lower
      bound > 0 on at least 4 of the 5 tasks.
  N2  recovery: mean score on the changed families' first 10 objects after each change INTO the changed world, MU-2 - MU-2
      without emotion: CI lower bound > 0 on at least 4 of the 5 tasks.
  N3  MU-2 - each deep-RL baseline (PPO, TD3, RL², VariBAD, and Stable-Baselines3 PPO and TD3), online AUC over the
      changing stream: CI lower bound > 0 on EVERY task.
  N4  no cost going back: mean score on those families' first 10 objects after each change BACK to the ordinary world,
      MU-2 - MU-2 without emotion: CI lower bound > -0.05 on every task.
"""
import glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.mubench.tasks import get_task                       # noqa: E402

TASKS = ("grasp", "push", "twist", "press", "drawer")
MU, NOEMO = __import__("os").environ.get("NS_MU", "mu2e5"), __import__("os").environ.get("NS_NOEMO", "mu2e_noemotion")
RL = tuple(__import__("os").environ.get("NS_RL", "ppo td3 rl2 varibad sb3ppo sb3td3").split())
PERIOD = int(__import__("os").environ.get("NS_PERIOD", 500))
SUFFIX = ("_wet", "_sticky", "_cold", "_swollen")
NATIVE_EXTRA = {}                                               # (no task needs exclusions beyond the native-name rule)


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
            for k, x in enumerate(lst):
                if "online" in x:
                    runs.setdefault(a, {})[seeds[k] if k < len(seeds) else f"{seeds[0]}#{k}"] = x["online"]
    return runs


def base(f):
    return f.split("_wet")[0].split("_sticky")[0].split("_cold")[0].split("_swollen")[0]


def changed_family_set(online, task):
    """The families the task's change() altered: family names in the stream that are not native to the task. (Until
    2026-10-08 this took every name ending in a change suffix, which on push also counted the native, never-changed
    look-alike family rubber_wet — OBS 5.74.)"""
    native = {f.name for f in get_task(task, "v2").families}
    return {base(f) for f in set(online["family"]) if f not in native and f.endswith(SUFFIX)}


def first_after(online, starts, n=10, task=None):
    """Mean score on the changed families' first n objects after each switch at `starts`."""
    fams = changed_family_set(online, task); sc = online["score"]; out = []
    for s0 in starts:
        idx = [i for i in range(s0, min(s0 + PERIOD, len(sc))) if base(online["family"][i]) in fams
               and (online["family"][i] not in NATIVE_EXTRA.get(task, ()))][:n]
        if idx:
            out.append(float(np.mean([sc[i] for i in idx])))
    return float(np.mean(out)) if out else float("nan")


def metrics(online, task):
    sc = np.array(online["score"]); N = len(sc)
    into = [s for s in range(PERIOD, N, 2 * PERIOD)]; back = [s for s in range(2 * PERIOD, N, 2 * PERIOD)]
    return dict(auc=float(sc.mean()), breaks=float(np.sum(online["broke"])), into=first_after(online, into, task=task),
                back=first_after(online, back, task=task), regimes=[float(sc[i:i + PERIOD].mean()) for i in range(0, N, PERIOD)])


def paired(r, a, b, key, task):
    seeds = sorted(set(r.get(a, {})) & set(r.get(b, {})))
    d = [metrics(r[a][s], task)[key] - metrics(r[b][s], task)[key] for s in seeds]
    return ci([v for v in d if np.isfinite(v)])


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/nonstat_remote/nonstat"
    R = {t: load(root, t) for t in TASKS}; R = {t: r for t, r in R.items() if r}
    if not R:
        print("no changing-world results"); return
    for t, r in R.items():
        print(f"\n=== {t}: per 500 objects (ordinary / CHANGED alternating), AUC, breaks, first-10 after a change in / back ===")
        for a in sorted(r, key=lambda a: -np.mean([metrics(x, t)["auc"] for x in r[a].values()])):
            M = [metrics(x, t) for x in r[a].values()]
            reg = np.mean([m["regimes"] for m in M], 0)
            print(f"  {a:15s} regimes {' '.join(f'{v:.3f}' for v in reg)} | AUC {np.mean([m['auc'] for m in M]):.4f} "
                  f"breaks {np.mean([m['breaks'] for m in M]):7.1f} | in {np.nanmean([m['into'] for m in M]):.3f} "
                  f"back {np.nanmean([m['back'] for m in M]):.3f}")
    V = lambda ok: "PASS" if ok else "FAIL"
    print()
    n_ok = 0
    for t, r in R.items():
        if MU in r and NOEMO in r:
            m, lo, hi = paired(r, MU, NOEMO, "auc", t); n_ok += lo > 0
            print(f"N1 {t:7s} AUC, emotion - no emotion {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f"N1 -> {V(n_ok >= 4)} ({n_ok}/{len(R)} tasks)")
    n_ok = 0
    for t, r in R.items():
        if MU in r and NOEMO in r:
            m, lo, hi = paired(r, MU, NOEMO, "into", t); n_ok += lo > 0
            print(f"N2 {t:7s} first 10 after a change, emotion - no emotion {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f"N2 -> {V(n_ok >= 4)} ({n_ok}/{len(R)} tasks)")
    oks = []
    for t, r in R.items():
        for b in RL:
            if b in r and MU in r:
                m, lo, hi = paired(r, MU, b, "auc", t); oks.append(lo > 0)
                print(f"N3 {t:7s} AUC, MU-2 - {b:8s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"N3 -> {V(bool(oks) and all(oks))}")
    oks = []
    for t, r in R.items():
        if MU in r and NOEMO in r:
            m, lo, hi = paired(r, MU, NOEMO, "back", t); oks.append(lo > -0.05)
            print(f"N4 {t:7s} first 10 after changing back, emotion - no emotion {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f"N4 -> {V(bool(oks) and all(oks))}")


if __name__ == "__main__":
    main()
