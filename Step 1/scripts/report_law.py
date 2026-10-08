"""A LAW ACROSS KINDS and NO FUTILE ATTEMPTS (OBS 5.74; IDEA.md "reasoning by structure", a first step).

  python "Step 1/scripts/report_law.py" ["Step 1/results/mind2_remote/mind2/stable"]

mu2e9 = mu2e6 (touch + vigilance) + (1) a law MU learns across all its cases — how the level a thing needs grows with how
it felt (censored regression on log feel) — which speaks only BEYOND experience (weighted by how unlike anything ever felt
this object feels), with v2.5's fragility-by-feel-class for a never-seen kind there; + (2) no futile attempts: a grip MU
believes cannot hold is never chosen while some grip might (the protocol has no "give up").
Stable-world runs (3,000-object online life, then the test streams), MuJoCo, seeds 150-159 on every task and 150-169 on
grasp. The never-seen test stream on grasp contains kettlebells (2.2-2.6 kg; heavier than anything met in life).

Predictions, fixed 2026-10-08 BEFORE any batch result. Development (the twin; seeds 1-2): every 300-object life and every
familiar / never-seen stream identical to mu2e6 except grasp never-seen (+0.024 on seed 1); the first kettlebell after a
300-object life lifted on seed 1 (score -0.23 -> +0.82), failed on seed 2 as mu2e6 did. Real MuJoCo, mu2e5 (OBS 5.68,
seeds 150-159): the first kettlebell fails on 2/10 seeds (felt first, then crept 5 -> 7 -> 10 -> 14 N), mean +0.62.
  L1  no cost in a stable world: online AUC over 3,000 objects, mu2e9 - mu2e6, paired 95% CI lower bound > -0.005 on
      EVERY task.
  L2  beyond experience: the first kettlebell of the never-seen stream (grasp, 20 seeds), score mu2e9 - mu2e6: mean > 0
      and paired CI lower bound > -0.05.
  L3  no cost after it: the later kettlebells' mean score, mu2e9 - mu2e6: CI lower bound > -0.03.
"""
import glob, json, sys
import numpy as np

TASKS = ("grasp", "push", "twist", "press", "drawer")
A, B = "mu2e9", "mu2e6"
sc = lambda r: r["success"] - 0.05 * r["attempts"] - 0.03 * r["probes"]


def ci(d, n=4000):
    rng = np.random.default_rng(0); d = np.asarray([v for v in d if np.isfinite(v)], float)
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    s = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)), len(d)


def load(root, task, agent):
    out = {}
    for f in sorted(glob.glob(f"{root}/{task}/mubench/mubench_{agent}_seeds*.json")):
        seed = f.split("seeds")[-1].split(".")[0]
        for x in json.load(open(f)).get(agent, []):
            out[seed] = x
    return out


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/mind2_remote/mind2/stable"
    V = lambda ok: "PASS" if ok else "FAIL"
    oks = []
    for t in TASKS:
        a, b = load(root, t, A), load(root, t, B)
        seeds = sorted(set(a) & set(b))
        if not seeds:
            continue
        d = [np.mean(a[s]["online"]["score"]) - np.mean(b[s]["online"]["score"]) for s in seeds]
        m, lo, hi, n = ci(d); oks.append(lo > -0.005)
        nov = ci([np.mean([sc(r) for r in a[s]["novel_rows"]]) - np.mean([sc(r) for r in b[s]["novel_rows"]]) for s in seeds])
        print(f"L1 {t:7s} online AUC {A} - {B} {m:+.4f} [{lo:+.4f}, {hi:+.4f}] (n={n}) | never-seen stream {nov[0]:+.4f} "
              f"[{nov[1]:+.4f}, {nov[2]:+.4f}]")
    print(f"L1 -> {V(bool(oks) and all(oks))}")
    a, b = load(root, "grasp", A), load(root, "grasp", B)
    first, later = [], []
    for s in sorted(set(a) & set(b)):
        ka = [r for r in a[s]["novel_rows"] if r["family"] == "kettlebell"]
        kb = [r for r in b[s]["novel_rows"] if r["family"] == "kettlebell"]
        if ka and kb:
            first.append(sc(ka[0]) - sc(kb[0]))
            if len(ka) > 1 and len(kb) > 1:
                later.append(np.mean([sc(r) for r in ka[1:]]) - np.mean([sc(r) for r in kb[1:]]))
            print(f"   seed {s}: first kettlebell {A} {[(t['kind'][0], t['F'], t['out'][0]) for t in ka[0]['trail']]} | "
                  f"{B} {[(t['kind'][0], t['F'], t['out'][0]) for t in kb[0]['trail']]}")
    m, lo, hi, n = ci(first)
    print(f"L2 first kettlebell, {A} - {B}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (n={n}) -> {V(m > 0 and lo > -0.05)}")
    m, lo, hi, n = ci(later)
    print(f"L3 later kettlebells, {A} - {B}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (n={n}) -> {V(lo > -0.03)}")


if __name__ == "__main__":
    main()
