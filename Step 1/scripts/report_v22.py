"""Verdicts on the v2.2 predictions V22a-V22f (OBS 5.53), from the v2.2 batch (fresh seeds 30-39).

  python "Step 1/scripts/report_v22.py" ["Step 1/results/v22_remote/v22"]

The tests were fixed BEFORE any v2.2 result existed (written before the v2.2 batch was launched, 2026-10-02):
  V22a MU-2 v2.2 on look-alike jars: mean break rate <= 0.05 AND mean success >= 0.95.
  V22b score, EACH stream: MU-2 v2.2 - RL² (3,000 objects): paired 95% CI lower bound > -0.02 (non-inferiority).
  V22c score, EACH stream: MU-2 v2.2 - RL² (60) AND MU-2 v2.2 - RL² (300): paired 95% CI lower bounds > 0.
  V22d first-try, EACH stream: MU-2 v2.2 - ladder (gentle, then double): paired 95% CI lower bound > 0.
  V22e feeling first by EVPI over past objects: look-alike jars score, MU-2 v2.2 - MU-2 v2: paired 95% CI lower bound > 0.
  V22f feel (M7): look-alike jars first-try, MU-2 v2.2 - visual22 (v2.2 with looks only): paired 95% CI lower bound > 0.
Pairing is by seed (same objects). Bootstrap: 4000 resamples of the seeds, percentile interval.
"""
import glob, json, sys
import numpy as np

STREAMS = ("familiar", "lookalike_jars", "novel")
score = lambda m: m["success"] - 0.05 * m["attempts"] - 0.03 * m["probes"]


def ci(d, n=4000):
    rng = np.random.default_rng(0); d = np.asarray(d, float)
    s = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def verdict(ok):
    return "PASS" if ok else "FAIL"


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/v22_remote/v22"
    runs = {}
    for f in sorted(glob.glob(f"{root}/mubench/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            runs.setdefault(a, []).extend(lst)
    have = lambda *a: all(x in runs for x in a)
    d = lambda a, b, st, f: [f(x[st]) - f(y[st]) for x, y in zip(runs[a], runs[b])]
    ft = lambda m: m["first_try_held"]
    print(f"agents: {sorted(runs)}; seeds per agent: { {a: len(v) for a, v in runs.items()} }\n")
    M = "mu2v22"
    if have(M):
        b = float(np.mean([x["lookalike_jars"]["broke"] for x in runs[M]])); s_ = float(np.mean([x["lookalike_jars"]["success"] for x in runs[M]]))
        print(f"V22a jars: breaks {b:.3f} (<= 0.05), success {s_:.3f} (>= 0.95)  -> {verdict(b <= 0.05 and s_ >= 0.95)}")
    for tag, other, f, thr, sts, what in (("V22b", "rl2", score, -0.02, STREAMS, "score vs RL²(3000), LB > -0.02"),
                                          ("V22c", "rl2@60", score, 0.0, STREAMS, "score vs RL²(60), LB > 0"),
                                          ("V22c", "rl2@300", score, 0.0, STREAMS, "score vs RL²(300), LB > 0"),
                                          ("V22d", "ladder", ft, 0.0, STREAMS, "first-try vs ladder, LB > 0"),
                                          ("V22e", "mu2v2", score, 0.0, ("lookalike_jars",), "jars score vs MU-2 v2, LB > 0"),
                                          ("V22f", "visual22", ft, 0.0, ("lookalike_jars",), "jars first-try vs visual22, LB > 0")):
        if not have(M, other):
            continue
        oks, parts = [], []
        for st in sts:
            m, lo, hi = ci(d(M, other, st, f)); oks.append(lo > thr)
            parts.append(f"{st} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(f"{tag}  {what}: " + "; ".join(parts) + f"  -> {verdict(all(oks))}")


if __name__ == "__main__":
    main()
