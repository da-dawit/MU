"""ANXIETY ON A POLISHED TABLE (OBS 5.80): the first mood that should buy performance in MU-Bench.

  python "Step 1/scripts/report_anxiety.py" ["Step 1/results/mind3_remote/mind3/stable"]

mu2e15 = mu2e13 + E2 v3 (anxiety -> checking: after a genuine betrayal, feel any object first, as far as experience says
changes come together). The push task's stable runs end with a POLISHED-TABLE stream (friction x0.4 under every puck but the
wet rubber one; pushing as usual sends 15-30 of 30 off the edge; a gentle test push feels the slickness). Every other task
checks the cost.

Predictions, fixed 2026-10-09 BEFORE any batch result (development, real MuJoCo, seeds 1-3, 300-object life + 60 polished
pucks: score per changed puck +0.015 / +0.033 / +0.034, falls 4->3, 4->2, 5->3; stable life -0.0002 to -0.0011, -0.0065 on
push seed 3):
  A1  score on the polished stream's changed pucks, mu2e15 - mu2e13: paired 95% CI lower bound > 0 (push, seeds 150-179).
  A2  pucks pushed off the edge on that stream, mu2e15 - mu2e13: CI upper bound < 0.
  A3  no cost: online AUC over 3,000 objects, mu2e15 - mu2e13: CI lower bound > -0.003 on EVERY task (seeds 150-159).
  A4  on the polished stream, mu2e15 pushes fewer pucks off than every deep-RL baseline (PPO, TD3, RL², VariBAD, SB3 PPO,
      MFEC): CI upper bound < 0.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_suite import ci, load, metrics                    # noqa: E402

TASKS = ("grasp", "push", "twist", "press", "drawer")
A, B = "mu2e15", "mu2e13"
RL = ("ppo", "td3", "rl2", "varibad", "sb3ppo", "mfec")
OTHER = ("mu2e5", "mu2e5_noemo")
sc = lambda r: r["success"] - 0.05 * r["attempts"] - 0.03 * r["probes"]


def polished(x):
    rows = [r for r in x.get("changed_all_rows", []) if r["family"].endswith("_polished")]
    return (float(np.mean([sc(r) for r in rows])) if rows else np.nan, float(sum(r["broke"] for r in rows)) if rows else np.nan,
            float(np.mean([r["first_try"] == "held" for r in rows])) if rows else np.nan)


def paired(ra, a, rb, b, f):
    seeds = sorted(set(ra.get(a, {})) & set(rb.get(b, {})))
    d = [f(ra[a][s]) - f(rb[b][s]) for s in seeds]
    return ci([v for v in d if np.isfinite(v)]) + (len(seeds),)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/mind3_remote/mind3/stable"
    V = lambda ok: "PASS" if ok else "FAIL"
    P = load(root, "push")
    print("=== the polished table (push): score per changed puck | falls | first-try (mean over seeds) ===")
    for a in (A, B) + OTHER + RL:
        if a in P:
            M = np.array([polished(x) for x in P[a].values()])
            print(f"  {a:12s} score {np.nanmean(M[:, 0]):.3f} | falls {np.nanmean(M[:, 1]):5.2f} | first-try {np.nanmean(M[:, 2]):.2f} (n={len(M)})")
    if A in P and B in P:
        m, lo, hi, n = paired(P, A, P, B, lambda x: polished(x)[0])
        print(f"A1 score, anxiety - none {m:+.4f} [{lo:+.4f}, {hi:+.4f}] (n={n}) -> {V(lo > 0)}")
        m, lo, hi, n = paired(P, A, P, B, lambda x: polished(x)[1])
        print(f"A2 falls, anxiety - none {m:+.2f} [{lo:+.2f}, {hi:+.2f}] -> {V(hi < 0)}")
    oks = []
    for t in TASKS:
        R = load(root, t)
        if A in R and B in R:
            m, lo, hi, n = paired(R, A, R, B, lambda x: metrics(x)["auc3000"])
            oks.append(lo > -0.003)
            print(f"A3 {t:7s} stable AUC, anxiety - none {m:+.4f} [{lo:+.4f}, {hi:+.4f}] (n={n})")
    print(f"A3 -> {V(len(oks) == len(TASKS) and all(oks))}")
    oks = []
    for b in RL:
        if A in P and b in P:
            m, lo, hi, n = paired(P, A, P, b, lambda x: polished(x)[1])
            oks.append(hi < 0)
            print(f"A4 falls, MU-2 with anxiety - {b:8s} {m:+.2f} [{lo:+.2f}, {hi:+.2f}] (n={n})")
    print(f"A4 -> {V(bool(oks) and all(oks))}")


if __name__ == "__main__":
    main()
