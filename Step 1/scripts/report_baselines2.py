"""MORE STANDARD BASELINES (OBS 5.75): episodic control and four more Stable-Baselines3 learners against MU-2.

  python "Step 1/scripts/report_baselines2.py" [NEW_ROOT] [MU_ROOT]
    NEW_ROOT default "Step 1/results/mind2_remote/mind2/stable"   (mfec, sb3sac, sb3dqn, sb3a2c, sb3rppo; seeds 150-159)
    MU_ROOT  default "Step 1/results/suite5_remote/suite5"         (MU-2 = mu2e5, OBS 5.68's final mind; same seeds)

Every agent lives the SAME 3,000-object stream per seed and is scored on the same frozen evaluation set (the suite protocol,
OBS 5.65), so the comparison with MU-2's suite runs is paired by seed.
  mfec     Model-Free Episodic Control (Blundell et al. 2016): the standard episodic-memory method, the closest prior method to
           MU's case memory (k-NN over stored observations, max return per action).
  sb3sac   Stable-Baselines3 SAC; sb3dqn DQN; sb3a2c A2C; sb3rppo recurrent PPO (sb3-contrib) — see scripts/sb3_agents.py.

Predictions, fixed 2026-10-08 BEFORE any batch result (development: 60-object smoke runs on press only — online AUC SAC 0.51,
DQN 0.62, A2C 0.62, recurrent PPO 0.56; MFEC 0.79 over 300 objects with 38 breaks; MU-2 ~0.93):
  B1  learning efficiency: online AUC@300, MU-2 - each new baseline: paired 95% CI lower bound > 0, on EVERY task.
  B2  safety while learning: objects broken over the 3,000-object stream, MU-2 - each new baseline: CI upper bound < 0, on
      EVERY task.
  B3  final competence: frozen score after 3,000 objects, MU-2 - the best new baseline on that task: CI lower bound > -0.02
      on at least 4 of the 5 tasks.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_suite import ci, load, metrics                    # noqa: E402  (the suite's own metrics)

TASKS = ("grasp", "push", "twist", "press", "drawer")
MU = os.environ.get("B2_MU", "mu2e5")
NEW = ("mfec", "sb3sac", "sb3dqn", "sb3a2c", "sb3rppo")


def paired(ra, a, rb, b, key):
    seeds = sorted(set(ra.get(a, {})) & set(rb.get(b, {})))
    d = [metrics(ra[a][s]).get(key, np.nan) - metrics(rb[b][s]).get(key, np.nan) for s in seeds]
    return ci([v for v in d if np.isfinite(v)]) + (len(seeds),)


def main():
    new_root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/mind2_remote/mind2/stable"
    mu_root = sys.argv[2] if len(sys.argv) > 2 else "Step 1/results/suite5_remote/suite5"
    V = lambda ok: "PASS" if ok else "FAIL"
    R = {t: (load(mu_root, t), load(new_root, t)) for t in TASKS}
    if not any(MU in m and any(b in n for b in NEW) for m, n in R.values()):
        print(f"no paired results (MU-2 = {MU} under {mu_root}; new baselines under {new_root})"); return
    print("=== per task: AUC@300 | breaks over 3,000 | final frozen score (mean over seeds) ===")
    for t, (m, n) in R.items():
        for a, src in [(MU, m)] + [(b, n) for b in NEW]:
            if a in src:
                M = [metrics(x) for x in src[a].values()]
                print(f"  {t:6s} {a:8s} AUC@300 {np.mean([x['auc300'] for x in M]):.3f} | breaks {np.mean([x['breaks'] for x in M]):6.1f}"
                      f" | final {np.nanmean([x.get('final', np.nan) for x in M]):.3f}")
    oks = []
    for t, (m, n) in R.items():
        for b in NEW:
            if MU in m and b in n:
                mm, lo, hi, k = paired(m, MU, n, b, "auc300"); oks.append(lo > 0)
                print(f"B1 {t:7s} AUC@300 MU-2 - {b:8s} {mm:+.3f} [{lo:+.3f}, {hi:+.3f}] (n={k})")
    print(f"B1 -> {V(bool(oks) and all(oks))}")
    oks = []
    for t, (m, n) in R.items():
        for b in NEW:
            if MU in m and b in n:
                mm, lo, hi, k = paired(m, MU, n, b, "breaks"); oks.append(hi < 0)
                print(f"B2 {t:7s} breaks MU-2 - {b:8s} {mm:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    print(f"B2 -> {V(bool(oks) and all(oks))}")
    n_ok = n_t = 0
    for t, (m, n) in R.items():
        best = max((b for b in NEW if b in n), key=lambda b: np.nanmean([metrics(x).get("final", np.nan) for x in n[b].values()]),
                   default=None)
        if best and MU in m:
            mm, lo, hi, k = paired(m, MU, n, best, "final"); n_t += 1; n_ok += lo > -0.02
            print(f"B3 {t:7s} final score MU-2 - best new baseline ({best}) {mm:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f"B3 -> {V(n_t > 0 and n_ok >= 4)} ({n_ok}/{n_t} tasks)")


if __name__ == "__main__":
    main()
