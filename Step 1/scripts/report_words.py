"""WORDS GROUNDED IN FEELING (OBS 5.72; IDEA.md MU-3: "MU can be told 'hot!' and believe it before touching").

  python "Step 1/scripts/report_words.py" ["Step 1/results/mind2_remote/mind2/words"]

Per seed: a parent lives 1,000 objects; a fresh child is raised by it for 300 objects (it answers calls and watches in every
arm; in 'told' and 'untold' it also NAMES things from its own felt knowledge: fragile / heavy / hot), lives 300 objects
alone, then meets 10 never-seen GLASS BRICKS (they look like bricks; they break at 6-8 N, while a brick is gripped at
10-14 N): labelled "fragile" in 'told' and in 'ungrounded' (raised without naming, so the word has no felt meaning for
it), unlabelled in 'untold'. MuJoCo grasp task, fresh seeds 180-199.

Predictions, fixed 2026-10-08 BEFORE any batch result (development: the twin, seeds 1-3: told broke 1 of 3 first glass
bricks, untold 3 of 3, ungrounded 3 of 3):
  W1  being told helps: the first glass brick broken, told - untold: paired 95% CI upper bound < 0.
  W2  only a GROUNDED word helps: the first glass brick broken, told - ungrounded: CI upper bound < 0.
  W3  a word without felt meaning does nothing: ungrounded - untold, first glass brick broken: |mean| < 0.15.
"""
import glob, json, sys
import numpy as np

ARMS = ("mu2w_told", "mu2w_untold", "mu2w_ungrounded")


def ci(d, n=4000):
    rng = np.random.default_rng(0); d = np.asarray(d, float)
    s = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/mind2_remote/mind2/words"
    R = {}
    for f in sorted(glob.glob(f"{root}/mubench/mubench_*seeds*.json")):
        seed = f.split("seeds")[-1].split(".")[0]
        for a, lst in json.load(open(f)).items():
            for x in lst:
                if "words" in x:
                    R.setdefault(a, {})[seed] = x["words"]
    if not R:
        print("no words results"); return
    print(f"=== words grounded in feeling: seeds per arm { {a: len(v) for a, v in R.items()} } ===")
    for a in ARMS:
        if a in R:
            w = list(R[a].values())
            print(f"  {a:16s} first glass brick broken {np.mean([x['first_broke'] for x in w]):.2f} | breaks over 10 "
                  f"{np.mean([x['test_breaks'] for x in w]):.2f} | first try held {np.mean([x['first_try'][0] == 'held' for x in w]):.2f} | "
                  f"'fragile' heard in childhood {np.mean([x['words_heard']['fragile'] for x in w]):.0f}")
    pair = lambda a, b: [R[a][s]["first_broke"] - R[b][s]["first_broke"] for s in sorted(set(R.get(a, {})) & set(R.get(b, {})))]
    V = lambda ok: "PASS" if ok else "FAIL"
    if "mu2w_told" in R and "mu2w_untold" in R:
        m, lo, hi = ci(pair("mu2w_told", "mu2w_untold"))
        print(f"W1 first glass brick broken, told - untold: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  -> {V(hi < 0)}")
    if "mu2w_told" in R and "mu2w_ungrounded" in R:
        m, lo, hi = ci(pair("mu2w_told", "mu2w_ungrounded"))
        print(f"W2 first glass brick broken, told - ungrounded: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  -> {V(hi < 0)}")
    if "mu2w_ungrounded" in R and "mu2w_untold" in R:
        m, lo, hi = ci(pair("mu2w_ungrounded", "mu2w_untold"))
        print(f"W3 a word without felt meaning, ungrounded - untold: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  -> {V(abs(m) < 0.15)}")


if __name__ == "__main__":
    main()
