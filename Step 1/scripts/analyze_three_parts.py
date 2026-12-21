"""Is the felt judge knowledge of the situation, and does it transfer? How often does MU finish a task? (OBS 5.287)

  python scripts/analyze_three_parts.py [results/box_f]

From results already on disk, nothing simulated. Deliberate practice's tries of all five lives (the first 96 worlds a
task, each with 16 of the life's own candidates, each carried out):

A. The judge's choice against a random choice, cross-validated by world (five folds), with parts of its felt space
   removed, and against fixed rules that look at nothing of the situation:
   - all: cw_judge.features;
   - grip only: height, squeeze, pace, place. It cannot see the scene, so it can only learn "this kind of grip is
     generally good";
   - no felt value: without the valence and the practised flag;
   - felt value only: those two alone (memory's and the gut's own say);
   - the fixed rules: the slowest pace, the firmest squeeze, the best-felt.
B. Transfer, the test of isomorphic thinking: a judge from the tries of the other three tasks, in the same felt space,
   the task's name hidden, choosing in the fourth, against a judge from that task's own other worlds. Success is
   centred on each world's mean in both, so that a task's level does not count.

C. From the benchmark tests (JDV2 on the development worlds, CNEW on the fresh ones): how often the task is finished
   (last fractional success 0.9 or more), in all worlds and in the default world P0; the range over lives; and the
   judge's gain on protocols of space A (its practice's) and of space B (never practised).
"""
from __future__ import annotations

import glob, json, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import cw_judge as CJ                                       # noqa: E402

TASKS = ("picking", "pick_and_place", "pushing", "stacking2")
N = CJ.NAMES
GRIP = [N.index(x) for x in ("h", "depth_cm", "rate_mm", "lat")]
FELT = [N.index(x) for x in ("valence", "practised")]
ALL = list(range(len(N)))
NOFELT = [i for i in ALL if i not in FELT]
K = 25
SPACE_A, SPACE_B = ("P0", "P1", "P3", "P4", "P5", "P7", "P10"), ("P2", "P6", "P8", "P9", "P11")


def boot(x, B=4000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def show(x):
    m, lo, hi = boot(x)
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def knn(Xtr, ytr, Xte, k=K):
    from sklearn.neighbors import NearestNeighbors
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    nn = NearestNeighbors(n_neighbors=min(k, len(ytr))).fit((Xtr - mu) / sd)
    return ytr[nn.kneighbors((Xte - mu) / sd, return_distance=False)].mean(1)


def life_data(path):
    """{task: (X (worlds, 16, F), Y (worlds, 16))}: the first 96 worlds with all 16 candidates."""
    d = json.load(open(path)); out = {}
    for task in TASKS:
        W = [w for w in d["tasks"].get(task, {}).get("worlds", []) if "scene" in w and len(w["real"]) == 16][:96]
        if not W:
            continue
        X = np.array([[CJ.features(w["scene"]["movable"], w["scene"]["home"],
                                   dict(g, depth=w["depth"][j], rate=w["rate"][j], valence=w["valence"][j]), g["subgoal"])
                       for j, g in enumerate(w["grips"])] for w in W], float)
        out[task] = (X, np.array([w["real"] for w in W], float))
    return out


def cv_gain(X, Y, cols, centred=False):
    """Gain of the judge's choice over a random one, per world, cross-validated by world."""
    nW = len(Y); folds = np.arange(nW) % 5; np.random.default_rng(0).shuffle(folds)
    T = Y - Y.mean(1, keepdims=True) if centred else Y
    P = np.zeros_like(Y)
    for f in range(5):
        tr, te = folds != f, folds == f
        P[te] = knn(X[tr][..., cols].reshape(-1, len(cols)), T[tr].reshape(-1), X[te][..., cols].reshape(-1, len(cols))).reshape(-1, 16)
    return Y[np.arange(nW), P.argmax(1)] - Y.mean(1)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/box_f"
    probe = os.path.join(root, "cw5_grasp", "probe")
    files = [os.path.join(probe, "choice_scene_s0.json")] + [os.path.join(probe, f"choice_dp_s{s}.json") for s in range(1, 5)]
    lives = [life_data(f) for f in files]

    print("A. The judge against a random choice (gain a decision, all five lives' worlds pooled, 95% CI over worlds)")
    print("   and against fixed rules that look at nothing of the situation")
    for task in TASKS:
        rows = {k: [] for k in ("all", "grip only", "no felt value", "felt value only", "slowest", "firmest", "best felt")}
        for L in lives:
            X, Y = L[task]; m = Y.mean(1); idx = np.arange(len(Y))
            rows["all"].append(cv_gain(X, Y, ALL)); rows["grip only"].append(cv_gain(X, Y, GRIP))
            rows["no felt value"].append(cv_gain(X, Y, NOFELT)); rows["felt value only"].append(cv_gain(X, Y, FELT))
            rows["slowest"].append(Y[idx, X[..., N.index("rate_mm")].argmin(1)] - m)
            rows["firmest"].append(Y[idx, X[..., N.index("depth_cm")].argmax(1)] - m)
            rows["best felt"].append(Y[idx, X[..., N.index("valence")].argmax(1)] - m)
        print(f"\n  {task} (random {np.mean([L[task][1].mean() for L in lives]):.3f}):")
        for k, v in rows.items():
            print(f"    {k:16s} {show(np.concatenate(v))}")

    print("\nB. Transfer: a judge from the other three tasks' tries against one from the task's own other worlds")
    for task in TASKS:
        own, other = [], []
        for L in lives:
            X, Y = L[task]
            own.append(cv_gain(X, Y, ALL, centred=True))
            Xo = np.concatenate([L[t][0].reshape(-1, len(N)) for t in TASKS if t != task])
            yo = np.concatenate([(L[t][1] - L[t][1].mean(1, keepdims=True)).reshape(-1) for t in TASKS if t != task])
            P = knn(Xo, yo, X.reshape(-1, len(N))).reshape(-1, 16)
            other.append(Y[np.arange(len(Y)), P.argmax(1)] - Y.mean(1))
        print(f"  {task:15s} own task {show(np.concatenate(own))}   other tasks only {show(np.concatenate(other))}")

    print("\nC. How often the task is finished (last fractional success >= 0.9)")
    arms = (("JDV2", "cw5_jd_tests", "development"), ("CNEW", "cw5_cf_new", "fresh"), ("CNEW2", "cw5_cf2_new", "fresh"))
    for tag, d_, what in arms:
        for task in TASKS:
            fs = sorted(glob.glob(os.path.join(root, d_, "tests", f"think_{task}_{tag}_s*.json")))
            if not fs:
                continue
            R = [json.load(open(f)) for f in fs]
            prot = lambda r: {p: np.asarray(v["last"], float) for p, v in r.items() if p.startswith("P") and isinstance(v, dict) and "last" in v}
            allv = [np.concatenate(list(prot(r).values())) for r in R]
            per = [v.mean() for v in allv]; done = np.concatenate(allv) >= 0.9
            p0 = np.concatenate([prot(r)["P0"] for r in R if "P0" in prot(r)]) if any("P0" in prot(r) for r in R) else np.array([])
            print(f"  {tag:5s} {what:11s} {task:15s} mean {np.mean(per):.3f}, lives {min(per):.3f}-{max(per):.3f}; finished {done.mean():.2f} of "
                  f"{done.size} worlds; default world P0 finished {(p0 >= 0.9).mean() if p0.size else float('nan'):.2f}")

    print("\nD. The judge's gain over PV2 on the development worlds, by space")
    for task in TASKS:
        a, b = {"A": [], "B": []}, {}
        for s in range(5):
            f1, f0 = (os.path.join(root, "cw5_jd_tests", "tests", f"think_{task}_JDV2_s{s}.json"),
                      os.path.join(root, "cw5_practised_v2", "tests", f"think_{task}_PV2_s{s}.json"))
            r1, r0 = json.load(open(f1)), json.load(open(f0))
            for sp, ps in (("A", SPACE_A), ("B", SPACE_B)):
                for p in ps:
                    if p in r1 and p in r0:
                        a[sp].append(np.asarray(r1[p]["last"], float) - np.asarray(r0[p]["last"], float))
        print(f"  {task:15s} space A (practised) {show(np.concatenate(a['A']))}   space B (never practised) {show(np.concatenate(a['B']))}")


if __name__ == "__main__":
    main()
