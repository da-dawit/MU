"""Verdicts on the MU-Bench v2 predictions B2a-B2j (OBS 5.59), from the v2 batch (fresh seeds 60-69; --bench v2: the
look-alike stream holds the jars AND the full/empty cans; the never-seen stream adds a wine glass and a kettlebell).
Same tests as B2a-B2j (OBS 5.57-5.58), re-labelled B2, fixed BEFORE any v2 result existed (2026-10-07).

  python "Step 1/scripts/report_b2.py" ["Step 1/results/b2_remote/b2"]

  B2a  MU-2 v2.4 on look-alike jars: mean break rate <= 0.05 AND mean success >= 0.95.
  B2b  the late-life fix: objects broken over the 3,000-object online stream, MU-2 v2.4: mean <= 5 per life, AND
        v2.4 - v2.3 paired 95% CI upper bound < 0.
  B2c  final score, EACH stream, MU-2 v2.4 - each of RL², PPO, VariBAD (3,000 objects, greedy): CI lower bound > -0.02.
  B2d  online AUC@300: MU-2 v2.4 - each of PPO, TD3, RL², VariBAD: CI lower bound > 0.
  B2e  evaluation-curve AUC: MU-2 v2.4 - each of PPO, TD3, RL², VariBAD: CI lower bound > 0.
  B2f  no late-life dip: the frozen score after 3,000 objects, MU-2 v2.4 - PPO and - VariBAD: CI lower bounds > -0.02.
  What each part of the mind buys (ablations, OBS 5.58):
  B2g  emotion (fear of the irreversible): objects broken over the online stream, MU-2 v2.4 - v2.4 without fear: CI upper
        bound < 0.
  B2h  feel (M7): look-alike jars first-try, MU-2 v2.4 - v2.4 with looks only (no feel, no heft): CI lower bound > 0.
  B2i  reasoning from past cases: look-alike jars final score, MU-2 v2.4 - MU-2 v2 (concepts only): CI lower bound > 0.
  B2j  analogy by essence: never-seen families first-try, MU-2 v2.4 - v2.4 without essence: CI lower bound > 0.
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
    root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/b2_remote/b2"
    runs = {}
    for f in sorted(glob.glob(f"{root}/mubench/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            runs.setdefault(a, []).extend(lst)
    M = "mu2v24"; have = lambda *a: all(x in runs for x in a)
    V = lambda ok: "PASS" if ok else "FAIL"
    d = lambda a, b, f: [f(x) - f(y) for x, y in zip(runs[a], runs[b])]
    print(f"agents: {sorted(runs)}; seeds: { {a: len(v) for a, v in runs.items()} }\n")
    if have(M):
        b = float(np.mean([x["lookalike_jars"]["broke"] for x in runs[M]])); s_ = float(np.mean([x["lookalike_jars"]["success"] for x in runs[M]]))
        print(f"B2a jars: breaks {b:.3f} (<= 0.05), success {s_:.3f} (>= 0.95)  -> {V(b <= 0.05 and s_ >= 0.95)}")
    if have(M, "mu2v23") and all("online" in x for x in runs[M] + runs["mu2v23"]):
        br = lambda x: float(np.sum(x["online"]["broke"]))
        mean_b = float(np.mean([br(x) for x in runs[M]])); m, lo, hi = ci(d(M, "mu2v23", br))
        print(f"B2b online breaks: v2.4 {mean_b:.1f} per life (<= 5); v2.4 - v2.3 {m:+.1f} [{lo:+.1f}, {hi:+.1f}] (UB < 0)  -> {V(mean_b <= 5 and hi < 0)}")
    oks, parts = [], []
    for b in ("rl2", "ppo", "varibad"):
        if have(M, b):
            for st in STREAMS:
                m, lo, hi = ci(d(M, b, lambda x: score(x[st]))); oks.append(lo > -0.02); parts.append(f"{b}/{st[:4]} {m:+.3f} [{lo:+.3f}]")
    print("B2c final score (LB > -0.02): " + "; ".join(parts) + f"  -> {V(oks and all(oks))}")
    if have(M) and all("online" in x for x in runs[M]):
        oks, parts = [], []
        for b in ("ppo", "td3", "rl2", "varibad"):
            if have(b) and all("online" in x for x in runs[b]):
                m, lo, hi = ci(d(M, b, lambda x: float(np.mean(x["online"]["score"][:300])))); oks.append(lo > 0); parts.append(f"{b} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print("B2d online AUC@300 (LB > 0): " + "; ".join(parts) + f"  -> {V(oks and all(oks))}")
    eauc = lambda x: float(np.mean([v["score"] for v in x["eval_curve"].values()]))
    last = lambda x: float(x["eval_curve"][max(x["eval_curve"], key=int)]["score"])
    if have(M) and all("eval_curve" in x for x in runs[M]):
        for tag, others, f, thr in (("B2e", ("ppo", "td3", "rl2", "varibad"), eauc, 0.0), ("B2f", ("ppo", "varibad"), last, -0.02)):
            oks, parts = [], []
            for b in others:
                if have(b) and all("eval_curve" in x for x in runs[b]):
                    m, lo, hi = ci(d(M, b, f)); oks.append(lo > thr); parts.append(f"{b} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            print(f"{tag} {'evaluation-curve AUC' if tag == 'B2e' else 'frozen score at 3,000 objects'} (LB > {thr}): " + "; ".join(parts) + f"  -> {V(oks and all(oks))}")
    abl = (("B2g", "mu2v24_nofear", "online breaks", lambda x: float(np.sum(x["online"]["broke"])), "ub<0"),
           ("B2h", "visual24", "jars first-try", lambda x: x["lookalike_jars"]["first_try_held"], "lb>0"),
           ("B2i", "mu2v2", "jars score", lambda x: score(x["lookalike_jars"]), "lb>0"),
           ("B2j", "mu2v24_noessence", "never-seen first-try", lambda x: x["novel"]["first_try_held"], "lb>0"))
    for tag, other, what, f, rule in abl:
        if have(M, other) and (what != "online breaks" or all("online" in x for x in runs[M] + runs[other])):
            m, lo, hi = ci(d(M, other, f)); ok = hi < 0 if rule == "ub<0" else lo > 0
            print(f"{tag} {what}: MU-2 v2.4 - {other} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  -> {V(ok)}")
    if have(M) and all("eval_curve" in x for x in runs[M]):
        print("     evaluation curves (mean frozen score at each checkpoint):")
        for a in ("mu2v24", "mu2v23", "ladder", "rl2", "varibad", "ppo", "td3", "oracle"):
            if have(a) and all("eval_curve" in x for x in runs[a]):
                ks = sorted(runs[a][0]["eval_curve"], key=int)
                print(f"       {a:8s} " + " ".join(f"{k}:{np.mean([x['eval_curve'][k]['score'] for x in runs[a]]):.3f}" for k in ks)
                      + f" | AUC {np.mean([eauc(x) for x in runs[a]]):.3f}")


if __name__ == "__main__":
    main()
