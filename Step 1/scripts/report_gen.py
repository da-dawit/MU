"""Parent and child across generations on MU-Bench v2 (IDEA.md pillar 1; OBS 5.63).

  python "Step 1/scripts/report_gen.py" ["Step 1/results/gen_remote/gen"]

Protocol (`run_mubench.py --dynasty 3 --life 1000 --leave 300 --bench v2`): generation 0 lives 1,000 objects alone. Each
later generation's child is BORN FRESH (nothing of the parent copied) and is raised by the previous generation's grown
child for its first 300 objects (childhood), then lives alone. Every arm meets the same objects with the same child seeds.
  mu2eg          the parent answers calls AND watches: it steps in before a grip it foresees will break the object
                 (feel it first / gentler), when that is worth its rising attention cost; its warning is also a word
                 ("that would break"), believed as far as the child trusts the parent
  mu2eg_nowords  the same, but a warning only redirects the act (it teaches nothing about breaking)
  mu2eg_calls    the parent only answers calls
  mu2eg_oracle   a parent who knows the hidden physics (calls + watching): the reference ceiling for help
  mu2eg_alone    no parent, ever
The child pays for the parent's attention: dyad score per object = success - 0.05 attempts - 0.03 hefts - the cost of
each call or warning, c(t) = 0.04 + 0.08 min(1, t/200).

Per seed, generations 1 and 2 are averaged (each was raised); GN6 looks at generation 2 alone (the grandchild).
Predictions, fixed 2026-10-07 BEFORE any batch result (development evidence: two tiny lives on the Mac, OBS 5.63):
  GN1  the parent keeps the child from breaking things: childhood breaks (objects 1-300), mu2eg - alone: CI upper bound < 0.
  GN2  a better childhood, counting the parent's time: childhood dyad score, mu2eg - alone: CI lower bound > 0.
  GN3  watching matters beyond being asked (a confidently wrong child does not call): childhood breaks, mu2eg - calls:
       CI upper bound < 0.
  GN4  nothing is lost when the parent leaves: dyad score over objects 301-1000, mu2eg - alone: CI lower bound > -0.01.
  GN5  weaning: the parent's help (calls + warnings) per object, objects 201-300 minus 1-100 (mu2eg): CI upper bound < 0.
  GN6  across generations, the grandchild too: generation 2's childhood breaks, mu2eg - alone: CI upper bound < 0.
  GN7  words: being told "that would break" teaches danger: breaks over objects 301-1000, mu2eg - nowords: CI upper
       bound < 0.
"""
import glob, json, sys
import numpy as np

LEAVE = int(__import__("os").environ.get("GEN_LEAVE", 300))
ARMS = ("mu2eg", "mu2eg_nowords", "mu2eg_calls", "mu2eg_oracle", "mu2eg_alone")


def ci(d, n=4000):
    rng = np.random.default_rng(0); d = np.asarray(d, float)
    s = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def load(root):
    runs = {}
    for f in sorted(glob.glob(f"{root}/mubench/mubench_*seeds*.json")) + sorted(glob.glob(f"{root}/mubench_*seeds*.json")):
        for a, lst in json.load(open(f)).items():
            for x in lst:
                if "dynasty" in x:
                    runs.setdefault(a, []).append(x["dynasty"])
    return runs


def gen_stats(c):
    sc = np.array(c["score"]) - np.array(c["help"]); br = np.array(c["broke"])
    hp = np.array(c["calls"]) + np.array(c["warns"])
    return dict(child_breaks=float(br[:LEAVE].sum()), child_score=float(sc[:LEAVE].mean()),
                after_score=float(sc[LEAVE:].mean()), after_breaks=float(br[LEAVE:].sum()),
                help_early=float(hp[:100].mean()), help_late=float(hp[200:LEAVE].mean()),
                calls=float(np.sum(c["calls"])), warns=float(np.sum(c["warns"])), breaks=float(br.sum()),
                trust=c.get("trust_end"))


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/gen_remote/gen"
    runs = load(root)
    if not runs:
        print("no dynasty results"); return
    for pre in ("mu2eg2", "mu2eg5"):                                 # the suite's arms (emotion v2 / final): same tests
        if any(a.startswith(pre) for a in runs):
            runs = {a.replace(pre, "mu2eg"): v for a, v in runs.items()}
    G = min(len(d) for lst in runs.values() for d in lst)
    print(f"=== parent and child across {G} generations; seeds per arm { {a: len(v) for a, v in runs.items()} } ===")
    S = {a: [[gen_stats(d[g]) for g in range(G)] for d in lst] for a, lst in runs.items()}
    keys = ("child_breaks", "child_score", "after_breaks", "after_score", "calls", "warns", "breaks")
    print(f"{'arm':14s} gen " + " ".join(f"{k:>13s}" for k in keys) + f" {'trust':>6s}")
    for a in [x for x in ARMS if x in S]:
        for g in range(G):
            vals = [np.mean([s[g][k] for s in S[a]]) for k in keys]
            tr = [s[g]["trust"] for s in S[a] if s[g]["trust"] is not None]
            print(f"{a:14s} {g:3d} " + " ".join(f"{v:13.3f}" for v in vals) + (f" {np.mean(tr):6.2f}" if tr else ""))
    if "mu2eg" not in S or "mu2eg_alone" not in S or G < 2:
        return
    raised = range(1, G)
    per = lambda a, k, gens=raised: [float(np.mean([s[g][k] for g in gens])) for s in S[a]]
    diff = lambda a, b, k, gens=raised: [x - y for x, y in zip(per(a, k, gens), per(b, k, gens))]
    V = lambda ok: "PASS" if ok else "FAIL"
    print()
    m, lo, hi = ci(diff("mu2eg", "mu2eg_alone", "child_breaks"))
    print(f"GN1 childhood breaks, raised - alone: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  -> {V(hi < 0)}")
    m, lo, hi = ci(diff("mu2eg", "mu2eg_alone", "child_score"))
    print(f"GN2 childhood dyad score, raised - alone: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  -> {V(lo > 0)}")
    if "mu2eg_calls" in S:
        m, lo, hi = ci(diff("mu2eg", "mu2eg_calls", "child_breaks"))
        print(f"GN3 childhood breaks, watching - calls only: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  -> {V(hi < 0)}")
    m, lo, hi = ci(diff("mu2eg", "mu2eg_alone", "after_score"))
    print(f"GN4 dyad score after the parent left (301-1000), raised - alone: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  -> {V(lo > -0.01)}")
    m, lo, hi = ci([x - y for x, y in zip(per("mu2eg", "help_late"), per("mu2eg", "help_early"))])
    print(f"GN5 weaning, help per object 201-300 minus 1-100: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  -> {V(hi < 0)}")
    if G >= 3:
        m, lo, hi = ci(diff("mu2eg", "mu2eg_alone", "child_breaks", gens=[2]))
        print(f"GN6 the grandchild (generation 2) childhood breaks, raised - alone: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  -> {V(hi < 0)}")
    if "mu2eg_nowords" in S:
        m, lo, hi = ci(diff("mu2eg", "mu2eg_nowords", "after_breaks"))
        print(f"GN7 words: breaks 301-1000, told - not told: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  -> {V(hi < 0)}")
    print("\nreference (no prediction):")
    for b in ("mu2eg_oracle", "mu2eg_calls", "mu2eg_nowords"):
        if b in S:
            for k in ("child_breaks", "child_score", "after_score"):
                m, lo, hi = ci(diff("mu2eg", b, k))
                print(f"  mu2eg - {b:13s} {k:13s} {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    for b in ("mu2eg_oracle", "mu2eg_calls", "mu2eg_nowords"):
        if b in S:
            m, lo, hi = ci(diff(b, "mu2eg_alone", "child_breaks"))
            print(f"  {b:13s} - alone  child_breaks {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
