"""Verdicts on the v1 predictions V1a-V1f (OBS 5.50), from the v1 batch (fresh seeds).

  python "Step 1/scripts/report_v1.py" ["Step 1/results/v1_remote/v1"]

The tests were fixed BEFORE any v1 result existed (written while the box was still in its smoke gate, 2026-10-02):
  V1a  MU-2 v1 on look-alike jars: mean break rate <= 0.05 AND mean success >= 0.95 (over seeds).
  V1b  first-try on look-alike jars, MU-2 v1 - RL² (3,000): paired bootstrap 95% CI lower bound > 0.
  V1c  score (success - 0.05 attempts - 0.03 hefts), on EACH stream:
         vs RL² (3,000): paired bootstrap 95% CI lower bound > -0.02 (non-inferiority, delta 0.02);
         vs RL² (60 objects, matched experience): paired 95% CI lower bound > 0.
  V1d  never-seen families, first-try: MU-2 v1 - MU-2 without essence AND MU-2 v1 - visual analogy: both CI lower bounds > 0.
  V1e  the fear dial, pooled over the three streams: mean breaks strictly fall AND mean actions (attempts + hefts) strictly
       rise from no fear -> fear 0.75 -> fear 0.9.
  V1f  MU-1, M2 split, pairs = (world, seed), 8 pairs: hazards MOVE (haz1): first approach full - no analogy, 95% CI upper
       bound < 0; hazards STAND STILL (haz0): 95% CI upper bound < +0.02.
Pairing is by seed (same objects, same worlds). Bootstrap: 4000 resamples of the pairs, percentile interval.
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
    root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/v1_remote/v1"
    runs = {}
    for f in sorted(glob.glob(f"{root}/mubench/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            runs.setdefault(a, []).extend(lst)
    have = lambda *a: all(x in runs for x in a)
    d = lambda a, b, st, f: [f(x[st]) - f(y[st]) for x, y in zip(runs[a], runs[b])]
    ft = lambda m: m["first_try_held"]
    print(f"agents: {sorted(runs)}; seeds per agent: { {a: len(v) for a, v in runs.items()} }\n")
    if have("mu2"):
        J = runs["mu2"]
        b = float(np.mean([x["lookalike_jars"]["broke"] for x in J])); s = float(np.mean([x["lookalike_jars"]["success"] for x in J]))
        print(f"V1a  jars: breaks {b:.3f} (<= 0.05), success {s:.3f} (>= 0.95)  -> {verdict(b <= 0.05 and s >= 0.95)}")
    if have("mu2", "rl2"):
        m, lo, hi = ci(d("mu2", "rl2", "lookalike_jars", ft))
        print(f"V1b  jars first-try MU-2 - RL²(3000): {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  -> {verdict(lo > 0)}")
    if have("mu2", "rl2"):
        oks = []
        for st in STREAMS:
            m, lo, hi = ci(d("mu2", "rl2", st, score)); oks.append(lo > -0.02)
            line = f"     {st:15s} score vs RL²(3000) {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (LB > -0.02)"
            if have("rl2@60"):
                m2, lo2, hi2 = ci(d("mu2", "rl2@60", st, score)); oks.append(lo2 > 0)
                line += f" | vs RL²(60) {m2:+.3f} [{lo2:+.3f}, {hi2:+.3f}] (LB > 0)"
            print(line)
        print(f"V1c  -> {verdict(all(oks))}")
    if have("mu2", "mu2_noessence", "visual"):
        m1, lo1, hi1 = ci(d("mu2", "mu2_noessence", "novel", ft)); m2, lo2, hi2 = ci(d("mu2", "visual", "novel", ft))
        print(f"V1d  never-seen first-try: - no essence {m1:+.3f} [{lo1:+.3f}, {hi1:+.3f}]; - visual {m2:+.3f} [{lo2:+.3f}, {hi2:+.3f}]"
              f"  -> {verdict(lo1 > 0 and lo2 > 0)}")
    if have("mu2_nofear", "mu2_fear75", "mu2"):
        dial = ("mu2_nofear", "mu2_fear75", "mu2")
        br = [float(np.mean([x[st]["broke"] for x in runs[a] for st in STREAMS])) for a in dial]
        ac = [float(np.mean([x[st]["attempts"] + x[st]["probes"] for x in runs[a] for st in STREAMS])) for a in dial]
        ok = br[0] > br[1] > br[2] and ac[0] < ac[1] < ac[2]
        print(f"V1e  fear dial (no fear, 0.75, 0.9): breaks {[round(v, 4) for v in br]}, actions {[round(v, 3) for v in ac]}  -> {verdict(ok)}")
        for st in STREAMS:
            print(f"       {st:15s} breaks {[round(float(np.mean([x[st]['broke'] for x in runs[a]])), 3) for a in dial]}"
                  f"  actions {[round(float(np.mean([x[st]['attempts'] + x[st]['probes'] for x in runs[a]])), 2) for a in dial]}")
    R = {}
    for f in glob.glob(f"{root}/mu/mu_*_*/mu_seed*.json"):
        r = json.load(open(f))
        if "M2" in r.get("probes", {}):
            R[(r["variant"], r["world"], r.get("seed", f.rsplit("seed", 1)[-1]))] = r["probes"]["M2"]
    pairs = [(w, s) for (v, w, s) in R if v == "full" and ("noanalogy", w, s) in R]
    if pairs:
        out = {}
        for k in ("haz1", "haz0"):
            out[k] = ci([R[("full", w, s)][k]["first_approach"] - R[("noanalogy", w, s)][k]["first_approach"] for w, s in pairs])
        (m1, lo1, hi1), (m0, lo0, hi0) = out["haz1"], out["haz0"]
        print(f"V1f  M2 split ({len(pairs)} pairs): hazards move {m1:+.3f} [{lo1:+.3f}, {hi1:+.3f}] (UB < 0); "
              f"stand still {m0:+.3f} [{lo0:+.3f}, {hi0:+.3f}] (UB < +0.02)  -> {verdict(hi1 < 0 and hi0 < 0.02)}")


if __name__ == "__main__":
    main()
