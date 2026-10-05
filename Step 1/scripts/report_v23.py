"""Verdicts on the v2.3 predictions V23a-V23g (OBS 5.56), from the v2.3 batch (fresh seeds 40-49).

  python "Step 1/scripts/report_v23.py" ["Step 1/results/v23_remote/v23"]

The tests were fixed BEFORE any v2.3 result existed (written before the batch was launched, 2026-10-05):
  V23a  MU-2 v2.3 on look-alike jars: mean break rate <= 0.05 AND mean success >= 0.95.
  V23b  final score, EACH stream, MU-2 v2.3 - RL² (3,000 objects, greedy): paired 95% CI lower bound > -0.02.
  V23c  final score, EACH stream, MU-2 v2.3 - PPO (3,000 objects, greedy): paired 95% CI lower bound > -0.02.
  V23d  online AUC@300 (the same 3,000-object stream): MU-2 v2.3 - each of PPO, TD3, RL², VariBAD: CI lower bound > 0.
  V23e  EVALUATION-curve AUC (mean frozen score at 25, 50, 100, 200, 300, 500, 1000, 2000, 3000 objects; RL greedy,
        MU without exploration and without memory writes): MU-2 v2.3 - PPO and MU-2 v2.3 - TD3: CI lower bounds > 0.
  V23f  evaluation-curve AUC: MU-2 v2.3 - RL² and MU-2 v2.3 - VariBAD: CI lower bounds > -0.02 (non-inferiority).
  V23g  look-alike jars final score, MU-2 v2.3 - MU-2 v2.2: CI lower bound > 0.
Pairing is by seed. Bootstrap: 4000 resamples of the seeds, percentile interval.
"""
import glob, json, sys
import numpy as np

STREAMS = ("familiar", "lookalike_jars", "novel")
score = lambda m: m["success"] - 0.05 * m["attempts"] - 0.03 * m["probes"]


def ci(d, n=4000):
    rng = np.random.default_rng(0); d = np.asarray(d, float)
    s = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/v23_remote/v23"
    runs = {}
    for f in sorted(glob.glob(f"{root}/mubench/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            runs.setdefault(a, []).extend(lst)
    M = "mu2v23"; have = lambda *a: all(x in runs for x in a)
    V = lambda a: "PASS" if a else "FAIL"
    d = lambda a, b, f: [f(x) - f(y) for x, y in zip(runs[a], runs[b])]
    print(f"agents: {sorted(runs)}; seeds: { {a: len(v) for a, v in runs.items()} }\n")
    if have(M):
        b = float(np.mean([x["lookalike_jars"]["broke"] for x in runs[M]])); s_ = float(np.mean([x["lookalike_jars"]["success"] for x in runs[M]]))
        print(f"V23a jars: breaks {b:.3f} (<= 0.05), success {s_:.3f} (>= 0.95)  -> {V(b <= 0.05 and s_ >= 0.95)}")
    for tag, other in (("V23b", "rl2"), ("V23c", "ppo")):
        if have(M, other):
            oks, parts = [], []
            for st in STREAMS:
                m, lo, hi = ci(d(M, other, lambda x: score(x[st]))); oks.append(lo > -0.02); parts.append(f"{st} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            print(f"{tag} final score vs {other} (LB > -0.02): " + "; ".join(parts) + f"  -> {V(all(oks))}")
    if have(M) and all("online" in x for x in runs[M]):
        oks, parts = [], []
        for b in ("ppo", "td3", "rl2", "varibad"):
            if have(b) and all("online" in x for x in runs[b]):
                m, lo, hi = ci(d(M, b, lambda x: float(np.mean(x["online"]["score"][:300])))); oks.append(lo > 0)
                parts.append(f"{b} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print("V23d online AUC@300 (LB > 0): " + "; ".join(parts) + f"  -> {V(oks and all(oks))}")
    eauc = lambda x: float(np.mean([v["score"] for v in x["eval_curve"].values()]))
    if have(M) and all("eval_curve" in x for x in runs[M]):
        for tag, others, thr in (("V23e", ("ppo", "td3"), 0.0), ("V23f", ("rl2", "varibad"), -0.02)):
            oks, parts = [], []
            for b in others:
                if have(b) and all("eval_curve" in x for x in runs[b]):
                    m, lo, hi = ci(d(M, b, eauc)); oks.append(lo > thr); parts.append(f"{b} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            print(f"{tag} evaluation-curve AUC (LB > {thr}): " + "; ".join(parts) + f"  -> {V(oks and all(oks))}")
        print("     evaluation curves (mean frozen score at each checkpoint):")
        for a in ("mu2v23", "mu2v22", "ladder", "rl2", "varibad", "ppo", "td3", "pg", "oracle"):
            if have(a) and all("eval_curve" in x for x in runs[a]):
                ks = sorted(runs[a][0]["eval_curve"], key=int)
                print(f"       {a:8s} " + " ".join(f"{k}:{np.mean([x['eval_curve'][k]['score'] for x in runs[a]]):.3f}" for k in ks)
                      + f" | AUC {np.mean([eauc(x) for x in runs[a]]):.3f}")
    if have(M, "mu2v22"):
        m, lo, hi = ci(d(M, "mu2v22", lambda x: score(x["lookalike_jars"])))
        print(f"V23g jars final score, v2.3 - v2.2: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  -> {V(lo > 0)}")


if __name__ == "__main__":
    main()
