"""MU-Bench FROM PIXELS (OBS 5.76; ADR-E49 neural senses): every agent's looks come from a frozen neural sense of the
object's rendered image instead of 8 given numbers (step1/mubench/vision.py; one autoencoder per task, trained before any
agent lives, on renders of ordinary-family objects only).

  python "Step 1/scripts/report_vision.py" [VISION_ROOT] [GIVEN_ROOT]
    VISION_ROOT default "Step 1/results/mind2_remote/mind2/vision"   (mu2e5 and the deep-RL baselines, --vision; 150-159)
    GIVEN_ROOT  default "Step 1/results/suite5_remote/suite5"         (mu2e5 with the given looks, OBS 5.68; same seeds)

Predictions, fixed 2026-10-08 BEFORE any batch result. Development (real MuJoCo, seed 1, 300-object life; a development
encoder of 600 images x 10 epochs, weaker than the batch's 2,000 x 40): press — life 0.907 from pixels vs 0.925 given,
never-seen 0.926 vs 0.912, breaks 2 vs 2; twist — life 0.907 vs 0.923, never-seen 0.903 vs 0.948, breaks 4 vs 2.
  V1  learning to see costs little: online AUC@300, MU-2 from pixels - MU-2 with given looks: paired 95% CI lower bound
      > -0.05 on EVERY task.
  V2  from pixels MU-2 still learns faster than deep RL from the same pixels: online AUC@300, MU-2 - each of PPO, TD3,
      RL², VariBAD, SB3 PPO (all from pixels): CI lower bound > 0 on EVERY task.
  V3  and breaks less while learning: objects broken over the 3,000-object stream, MU-2 - each of them: CI upper bound < 0
      on EVERY task.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_suite import ci, load, metrics                    # noqa: E402

TASKS = ("grasp", "push", "twist", "press", "drawer")
MU = "mu2e5"
RLV = ("ppo", "td3", "rl2", "varibad", "sb3ppo")


def paired(ra, a, rb, b, key):
    seeds = sorted(set(ra.get(a, {})) & set(rb.get(b, {})))
    d = [metrics(ra[a][s]).get(key, np.nan) - metrics(rb[b][s]).get(key, np.nan) for s in seeds]
    return ci([v for v in d if np.isfinite(v)]) + (len(seeds),)


def main():
    vroot = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/mind2_remote/mind2/vision"
    groot = sys.argv[2] if len(sys.argv) > 2 else "Step 1/results/suite5_remote/suite5"
    V = lambda ok: "PASS" if ok else "FAIL"
    R = {t: (load(vroot, t), load(groot, t)) for t in TASKS}
    if not any(v for v, _ in R.values()):
        print(f"no vision results under {vroot}"); return
    print("=== per task, from pixels: AUC@300 | breaks over 3,000 | final frozen score (mean over seeds); [given looks] ===")
    for t, (v, g) in R.items():
        for a in (MU,) + RLV:
            if a in v:
                M = [metrics(x) for x in v[a].values()]
                ref = f" [given: AUC@300 {np.mean([metrics(x)['auc300'] for x in g[a].values()]):.3f}]" if a in g else ""
                print(f"  {t:6s} {a:8s} AUC@300 {np.mean([x['auc300'] for x in M]):.3f} | breaks {np.mean([x['breaks'] for x in M]):6.1f}"
                      f" | final {np.nanmean([x.get('final', np.nan) for x in M]):.3f}{ref}")
    oks = []
    for t, (v, g) in R.items():
        if MU in v and MU in g:
            m, lo, hi, n = paired(v, MU, g, MU, "auc300"); oks.append(lo > -0.05)
            print(f"V1 {t:7s} AUC@300 MU-2 pixels - given looks {m:+.4f} [{lo:+.4f}, {hi:+.4f}] (n={n})")
    print(f"V1 -> {V(len(oks) == len(TASKS) and all(oks))}")
    oks = []
    for t, (v, g) in R.items():
        for b in RLV:
            if MU in v and b in v:
                m, lo, hi, n = paired(v, MU, v, b, "auc300"); oks.append(lo > 0)
                print(f"V2 {t:7s} AUC@300 MU-2 - {b:8s} (pixels) {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (n={n})")
    print(f"V2 -> {V(bool(oks) and all(oks))}")
    oks = []
    for t, (v, g) in R.items():
        for b in RLV:
            if MU in v and b in v:
                m, lo, hi, n = paired(v, MU, v, b, "breaks"); oks.append(hi < 0)
                print(f"V3 {t:7s} breaks MU-2 - {b:8s} (pixels) {m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    print(f"V3 -> {V(bool(oks) and all(oks))}")


if __name__ == "__main__":
    main()
