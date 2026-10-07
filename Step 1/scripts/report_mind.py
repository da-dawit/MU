"""Verdicts on the "mind" predictions KI1, PA1-PA3, BO1 (OBS 5.61): knowing itself, the parent, the body's pain.
Batch `run_queue_mind.sh` (MU-Bench v2 + the changed world, fresh seeds 80-89).

  python "Step 1/scripts/report_mind.py" ["Step 1/results/mind_remote/mind"]

Fixed BEFORE any result existed (2026-10-07):
  KI1  knowing itself: the expected calibration error of MU's self-predictions (its belief that a grip will hold, against
       what happened; all grips on the test streams; 5 equal-width bins) is <= 0.05 for mu2ep, averaged over seeds.
  PA1  honest calls: mu2ep's calls per object on FAMILIAR objects <= 0.02, and on look-alike + never-seen objects >= 0.05.
  PA2  weaning: over the 3,000-object online life, mu2ep's calls per object in objects 2001-3000 minus in objects 1-300:
       paired 95% CI upper bound < 0.
  PA3  internalisation: the child whose parent left after childhood (mu2ep_wean) against a child raised without a parent
       (mu2eb): final score on every test stream, CI lower bound > -0.02.
  BO1  the body's pain: pain per hot pan, mu2eb - mu2eb_nopain: mean <= 0 (pain-awareness never adds burns).
"""
import glob, json, sys
import numpy as np


def ci(d, n=4000):
    rng = np.random.default_rng(0); d = np.asarray(d, float)
    s = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def ece(P, Y, bins=5):
    P, Y = np.asarray(P, float), np.asarray(Y, float); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (P >= lo) & ((P < hi) | (hi == 1.0))
        if m.any():
            e += m.mean() * abs(P[m].mean() - Y[m].mean())
    return e


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/mind_remote/mind"
    R = {}
    for f in sorted(glob.glob(f"{root}/mubench/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            R.setdefault(a, []).extend(lst)
    V = lambda ok: "PASS" if ok else "FAIL"
    score = lambda m: m["success"] - 0.05 * m["attempts"] - 0.03 * m["probes"] - 0.08 * m.get("calls", 0)
    tests = ("familiar", "lookalike_jars", "novel")
    if "mu2ep" in R:
        E = []
        for x in R["mu2ep"]:
            P, Y = [], []
            for st in tests:
                for row in x[f"{st}_rows"]:
                    for t in row["trail"]:
                        if t["kind"] == "grasp" and t.get("pred") is not None:
                            P.append(t["pred"]); Y.append(t["out"] == "held")
            E.append(ece(P, Y))
        print(f"KI1 calibration error of self-prediction: {np.mean(E):.3f} per seed {np.round(E, 3).tolist()} (<= 0.05)  -> {V(np.mean(E) <= 0.05)}")
        fam = np.mean([x["familiar"]["calls"] for x in R["mu2ep"]])
        other = np.mean([np.mean([x["lookalike_jars"]["calls"], x["novel"]["calls"]]) for x in R["mu2ep"]])
        print(f"PA1 calls per object: familiar {fam:.3f} (<= 0.02), look-alike + never-seen {other:.3f} (>= 0.05)  -> {V(fam <= 0.02 and other >= 0.05)}")
        if all("online" in x and "calls" in x["online"] for x in R["mu2ep"]):
            dlt = [np.mean(x["online"]["calls"][2000:3000]) - np.mean(x["online"]["calls"][:300]) for x in R["mu2ep"]]
            m, lo, hi = ci(dlt)
            print(f"PA2 weaning, calls late - early: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (UB < 0)  -> {V(hi < 0)}")
    if "mu2ep_wean" in R and "mu2eb" in R:
        oks, parts = [], []
        for st in tests:
            m, lo, hi = ci([score(a[st]) - score(b[st]) for a, b in zip(R["mu2ep_wean"], R["mu2eb"])]); oks.append(lo > -0.02)
            parts.append(f"{st} {m:+.3f} [{lo:+.3f}]")
        print("PA3 parent left after childhood vs never had one (LB > -0.02): " + "; ".join(parts) + f"  -> {V(all(oks))}")
    if "mu2eb" in R and "mu2eb_nopain" in R:
        pain = lambda x: np.mean([r["pain"] for r in x["familiar_rows"] if r["family"] == "pan"] or [np.nan])
        m, lo, hi = ci([pain(a) - pain(b) for a, b in zip(R["mu2eb"], R["mu2eb_nopain"])])
        print(f"BO1 pain per hot pan, with - without pain in value: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (mean <= 0)  -> {V(m <= 0)}")


if __name__ == "__main__":
    main()
