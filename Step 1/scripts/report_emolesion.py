"""CLEAN LESIONS of the final emotion (OBS 5.77): which part of emotion buys what.

  python "Step 1/scripts/report_emolesion.py" [MIND2_ROOT] [SUITE5_ROOT]
    MIND2_ROOT  default "Step 1/results/mind2_remote/mind2"   (nonstat/ and stable/: the lesions, seeds 200-209 / 150-159)
    SUITE5_ROOT default "Step 1/results/suite5_remote/suite5" (mu2e5 on the stable suite, seeds 150-159)

Until now "MU-2 without emotion" was `mu2e_noemotion`: the v1 code path, which ALSO lacks the feel law (fragility goes with
feel — memory, not emotion). So OBS 5.68-5.70's emotion effects (S4, S5, N1-N4) are "emotion + the feel law vs neither".
The clean lesions remove only emotion from the final mind (mu2e5 = MU2EB e1v2 + blame by looks + the feel law):
  mu2e5_noemo   E1-E4 all off (no case trust, no mood, the same innate fear, no jump); the feel law, pain, self-prediction kept
  mu2e5_onlyE1  E1 only (surprise decides how far to trust each memory)
  mu2e5_noE2    without E2 (mood -> shared doubt)        mu2e5_noE3  without E3 (fear rising after losses)
  mu2e5_noE4    without E4 (the jump when stuck)

Predictions, fixed 2026-10-08 BEFORE any batch result. Development (real MuJoCo, seed 1, 300-object life then 40 objects of
the changed world): press — life mu2e5 0.925, noemo 0.878 (mu2e_noemotion 0.867), changed first-try 0.21 vs 0.00; twist —
life 0.923 vs 0.910 (0.901), changed first-try 0.50 vs 0.00. Lesioning E2 or E3 left every outcome IDENTICAL (mood never
exceeds 0.005 since OBS 5.66 damped it, and its link is clipped at hcp = 0.5; fear rose after breaks but changed no
decision). Lesioning E4: life -0.007 (press) / -0.012 (twist); changed first-try +0.29 on press (the jump overshoots).
  EL1  emotion, cleanly lesioned, buys performance in the changing world: online AUC over the changing stream, mu2e5 -
       mu2e5_noemo: paired 95% CI lower bound > 0 on at least 4 of the 5 tasks.
  EL2  and in the changed world: first-try success on the changed objects of the changed test stream (stable runs), mu2e5 -
       mu2e5_noemo: CI lower bound > 0 on at least 4 of the 5 tasks.
  EL3  E1 is the active ingredient: changing-world AUC, mu2e5_onlyE1 - mu2e5_noemo: CI lower bound > 0 on at least 4 of 5.
  EL4  E2 and E3 are inert: changing-world AUC, |mean(mu2e5 - mu2e5_noE2)| < 0.002 and |mean(mu2e5 - mu2e5_noE3)| < 0.002
       on EVERY task.
  EL5  the jump pays in a stable life: online AUC over 3,000 objects (stable runs), mu2e5 - mu2e5_noE4: CI lower bound > 0
       on at least 3 of the 5 tasks.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_suite import ci, load, metrics                    # noqa: E402

TASKS = ("grasp", "push", "twist", "press", "drawer")
MU = "mu2e5"


def paired(ra, a, rb, b, key):
    seeds = sorted(set(ra.get(a, {})) & set(rb.get(b, {})))
    d = [metrics(ra[a][s]).get(key, np.nan) - metrics(rb[b][s]).get(key, np.nan) for s in seeds]
    return ci([v for v in d if np.isfinite(v)]) + (len(seeds),)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/mind2_remote/mind2"
    s5 = sys.argv[2] if len(sys.argv) > 2 else "Step 1/results/suite5_remote/suite5"
    V = lambda ok: "PASS" if ok else "FAIL"
    NS = {t: load(f"{root}/nonstat", t) for t in TASKS}
    ST = {t: load(f"{root}/stable", t) for t in TASKS}
    S5 = {t: load(s5, t) for t in TASKS}
    n_ok = n = 0
    for t in TASKS:
        if MU in NS[t] and "mu2e5_noemo" in NS[t]:
            m, lo, hi, k = paired(NS[t], MU, NS[t], "mu2e5_noemo", "auc3000"); n += 1; n_ok += lo > 0
            m2, lo2, hi2, _ = paired(NS[t], MU, NS[t], "mu2e_noemotion", "auc3000") if "mu2e_noemotion" in NS[t] else (np.nan,) * 4
            print(f"EL1 {t:7s} changing-world AUC, emotion - clean lesion {m:+.4f} [{lo:+.4f}, {hi:+.4f}] (n={k}) "
                  f"| vs the old lesion {m2:+.4f}")
    print(f"EL1 -> {V(n_ok >= 4)} ({n_ok}/{n} tasks)")
    n_ok = n = 0
    for t in TASKS:
        if MU in S5[t] and "mu2e5_noemo" in ST[t]:
            m, lo, hi, k = paired(S5[t], MU, ST[t], "mu2e5_noemo", "changed_ft"); n += 1; n_ok += lo > 0
            print(f"EL2 {t:7s} changed first-try, emotion - clean lesion {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (n={k})")
    print(f"EL2 -> {V(n_ok >= 4)} ({n_ok}/{n} tasks)")
    n_ok = n = 0
    for t in TASKS:
        if "mu2e5_onlyE1" in NS[t] and "mu2e5_noemo" in NS[t]:
            m, lo, hi, k = paired(NS[t], "mu2e5_onlyE1", NS[t], "mu2e5_noemo", "auc3000"); n += 1; n_ok += lo > 0
            print(f"EL3 {t:7s} changing-world AUC, E1 only - clean lesion {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f"EL3 -> {V(n_ok >= 4)} ({n_ok}/{n} tasks)")
    oks = []
    for t in TASKS:
        for b in ("mu2e5_noE2", "mu2e5_noE3"):
            if MU in NS[t] and b in NS[t]:
                m, lo, hi, k = paired(NS[t], MU, NS[t], b, "auc3000"); oks.append(abs(m) < 0.002)
                print(f"EL4 {t:7s} changing-world AUC, mu2e5 - {b} {m:+.5f} [{lo:+.5f}, {hi:+.5f}]")
    print(f"EL4 -> {V(bool(oks) and all(oks))}")
    n_ok = n = 0
    for t in TASKS:
        if MU in S5[t] and "mu2e5_noE4" in ST[t]:
            m, lo, hi, k = paired(S5[t], MU, ST[t], "mu2e5_noE4", "auc3000"); n += 1; n_ok += lo > 0
            print(f"EL5 {t:7s} stable AUC (3,000), mu2e5 - without the jump {m:+.4f} [{lo:+.4f}, {hi:+.4f}] (n={k})")
    print(f"EL5 -> {V(n_ok >= 3)} ({n_ok}/{n} tasks)")


if __name__ == "__main__":
    main()
