"""Verdicts on the emotion predictions EM1-EM6 (OBS 5.60): MU-2 WITH EMOTION (MU2E) against its own lesions and the RL
baselines. Batch `run_queue_emo.sh` (MU-Bench v1 + the changed world, fresh seeds 70-79) and the v2 batch (`run_queue_b2.sh`,
seeds 60-69, which now also runs mu2e and mu2e_nojump).

  python "Step 1/scripts/report_emo.py" ["Step 1/results/emo_remote/emo"] ["Step 1/results/b2_remote/b2"]

Fixed BEFORE any result existed (2026-10-07):
  EM1  IDEA.md M3, emotion lets memory let go: in the changed world (wet bricks and jars), first-try success on the WET
       objects, MU-2 with emotion - MU-2 without emotion: paired 95% CI lower bound > 0.
  EM2  recovery speed: attempts per wet object, with - without emotion: CI upper bound < 0.
  EM3  the emotion -> memory link (shared doubt): wet first-try, mu2e - mu2e_nolink: |mean| < 0.05 (no effect expected
       here: surprise against past cases is already decisive for each family; OBS 5.60).
  EM4  IDEA.md M4, the jump: (v2 batch) kettlebell success, mu2e - mu2e_nojump: CI lower bound > 0.
  EM5  caution from mood: objects broken over the 3,000-object online stream, mu2e - mu2e_nomood (same innate fear):
       CI upper bound < 0.
  EM6  emotion costs nothing elsewhere: final score on the familiar, look-alike and never-seen streams, mu2e - mu2v24:
       CI lower bound > -0.02 on each.
Also printed: MU-2 with emotion against RL², VariBAD, PPO and TD3 (final scores, online AUC@300, evaluation-curve AUC).
"""
import glob, json, sys
import numpy as np

score = lambda m: m["success"] - 0.05 * m["attempts"] - 0.03 * m["probes"]


def ci(d, n=4000):
    rng = np.random.default_rng(0); d = np.asarray(d, float)
    s = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def load(root):
    runs = {}
    for f in sorted(glob.glob(f"{root}/mubench/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            runs.setdefault(a, []).extend(lst)
    return runs


def wet(x, f):
    rows = [r for r in x.get("changed_rows", []) if r["family"].endswith("_wet")]
    return float(np.mean([f(r) for r in rows])) if rows else float("nan")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/emo_remote/emo"
    root2 = sys.argv[2] if len(sys.argv) > 2 else "Step 1/results/b2_remote/b2"
    R = load(root); R2 = load(root2)
    V = lambda ok: "PASS" if ok else "FAIL"
    d = lambda runs, a, b, f: [f(x) - f(y) for x, y in zip(runs[a], runs[b])]
    have = lambda runs, *a: all(x in runs for x in a)
    ft = lambda r: float(r["first_try"] == "held")
    if have(R, "mu2e", "mu2e_noemotion"):
        m, lo, hi = ci(d(R, "mu2e", "mu2e_noemotion", lambda x: wet(x, ft)))
        print(f"EM1 wet first-try, with - without emotion: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  -> {V(lo > 0)}")
        m, lo, hi = ci(d(R, "mu2e", "mu2e_noemotion", lambda x: wet(x, lambda r: r["attempts"])))
        print(f"EM2 attempts per wet object, with - without: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  -> {V(hi < 0)}")
    if have(R, "mu2e", "mu2e_nolink"):
        m, lo, hi = ci(d(R, "mu2e", "mu2e_nolink", lambda x: wet(x, ft)))
        print(f"EM3 wet first-try, with - without the link: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  -> {V(abs(m) < 0.05)} (no effect expected)")
    if have(R2, "mu2e", "mu2e_nojump"):
        kb = lambda x: float(np.mean([r["success"] for r in x["novel_rows"] if r["family"] == "kettlebell"] or [np.nan]))
        m, lo, hi = ci(d(R2, "mu2e", "mu2e_nojump", kb))
        print(f"EM4 kettlebell success, with - without the jump: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  -> {V(lo > 0)}")
    if have(R, "mu2e", "mu2e_nomood") and all("online" in x for x in R["mu2e"] + R["mu2e_nomood"]):
        m, lo, hi = ci(d(R, "mu2e", "mu2e_nomood", lambda x: float(np.sum(x["online"]["broke"]))))
        print(f"EM5 online breaks, with - without mood: {m:+.1f} [{lo:+.1f}, {hi:+.1f}]  -> {V(hi < 0)}")
    if have(R, "mu2e", "mu2v24"):
        oks, parts = [], []
        for st in ("familiar", "lookalike_jars", "novel"):
            m, lo, hi = ci(d(R, "mu2e", "mu2v24", lambda x: score(x[st]))); oks.append(lo > -0.02); parts.append(f"{st} {m:+.3f} [{lo:+.3f}]")
        print("EM6 final score, mu2e - mu2v24 (LB > -0.02): " + "; ".join(parts) + f"  -> {V(all(oks))}")
    print("\nMU-2 with emotion against the RL baselines (paired over seeds):")
    eauc = lambda x: float(np.mean([v["score"] for v in x["eval_curve"].values()]))
    for b in ("rl2", "varibad", "ppo", "td3"):
        if not have(R, "mu2e", b):
            continue
        parts = [f"{st[:4]} {ci(d(R, 'mu2e', b, lambda x, st=st: score(x[st])))[0]:+.3f}" for st in ("familiar", "lookalike_jars", "novel", "changed") if st in R["mu2e"][0]]
        if all("online" in x for x in R["mu2e"] + R[b]):
            parts.append(f"onlineAUC300 {ci(d(R, 'mu2e', b, lambda x: float(np.mean(x['online']['score'][:300]))))[0]:+.3f}")
        if all("eval_curve" in x for x in R["mu2e"] + R[b]):
            parts.append(f"evalAUC {ci(d(R, 'mu2e', b, eauc))[0]:+.3f}")
        print(f"   vs {b:8s} " + "  ".join(parts))


if __name__ == "__main__":
    main()
