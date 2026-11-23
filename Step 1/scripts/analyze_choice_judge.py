"""Could a felt judge of grips, learned from tries, choose better than chance? (ADR-E87's feasibility; OBS 5.282.)

  python scripts/analyze_choice_judge.py results/box_f/cw5_grasp/probe/choice_scene_s0.json [--tasks picking,...]

The choice probe with --scene keeps, for every world, its scene and its 16 candidate grips, each carried out (its
real last fractional success). Here each candidate becomes a point in a felt space of its arrangement relative to the
scene, and a judge learns from the tries of other worlds what success a point brings (cross-validated by world, five
folds: no world's tries ever judge that world). Its choice in each held-out world is the candidate it values most.
Reported per task: the judge's choice against a random choice (paired by world, bootstrap CI), against the best
candidate, and against the split oracle (OBS 5.282: the recalled grip that did best on two of its copies, judged on
the other two). Features (all relative to the scene):
- the grip's axis against the way to the goal (cos^2), the third finger's side (toward or away from the goal);
- which fingers grip (the pair), how far they swing round to their faces (the mapping's cost);
- the turn the goal asks for (degrees, its symmetry counted), the way's length and rise;
- height on the face, squeeze, pace, place along the face; the felt valence; whether the recall was practised.
Judges: k nearest neighbours in the standardized space, and gradient-boosted trees if scikit-learn is there.
"""
from __future__ import annotations

import json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import cw_judge as CJ                                     # noqa: E402


def feats(scene, g, valence, depth, rate):
    """The felt space is cw_judge.features (the one definition, shared with the mind)."""
    return CJ.features(scene["movable"], scene["home"], dict(g, depth=depth, rate=rate, valence=valence), g["subgoal"])


NAMES = CJ.NAMES


def boot(x, B=4000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def knn_predict(Xtr, ytr, Xte, k=25):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B_ = (Xtr - mu) / sd, (Xte - mu) / sd
    d = ((B_[:, None, :] - A[None, :, :]) ** 2).sum(-1)
    idx = np.argsort(d, 1)[:, :k]
    return ytr[idx].mean(1)


def main():
    path = sys.argv[1]; tasks = None
    for i, x in enumerate(sys.argv):
        if x == "--tasks":
            tasks = sys.argv[i + 1].split(",")
    d = json.load(open(path))
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    except Exception:
        HGB = None
    for task, v in d["tasks"].items():
        if tasks and task not in tasks:
            continue
        W = [w for w in v["worlds"] if "scene" in w and len(w["real"]) == 16]
        if len(W) < 20:
            print(f"{task}: {len(W)} worlds with scenes (too few)"); continue
        X = np.array([[feats(w["scene"], g, w["valence"][j], w["depth"][j], w["rate"][j]) for j, g in enumerate(w["grips"])] for w in W])
        Y = np.array([w["real"] for w in W])                                   # (worlds, 16)
        nW = len(W); folds = np.arange(nW) % 5
        rng = np.random.default_rng(0); rng.shuffle(folds)
        pred = {"knn": np.zeros_like(Y)}
        if HGB is not None:
            pred["trees"] = np.zeros_like(Y)
        for f in range(5):
            tr, te = folds != f, folds == f
            Xtr, ytr = X[tr].reshape(-1, X.shape[-1]), Y[tr].reshape(-1)
            Xte = X[te].reshape(-1, X.shape[-1])
            pred["knn"][te] = knn_predict(Xtr, ytr, Xte).reshape(-1, 16)
            if HGB is not None:
                m = HGB(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, random_state=0).fit(Xtr, ytr)
                pred["trees"][te] = m.predict(Xte).reshape(-1, 16)
        mean_ = Y.mean(1)
        # the split oracle (OBS 5.282): the recalled grip best on two copies, judged on the other two
        sp = []
        for y in Y:
            g = y.reshape(4, 4)
            for a_, b_ in (((0, 1), (2, 3)), ((2, 3), (0, 1))):
                k_ = int(np.argmax(g[:, list(a_)].mean(1))); sp.append(g[k_, list(b_)].mean() - g[:, list(b_)].mean())
        print(f"\n{task}: {nW} worlds x 16 candidates; random {mean_.mean():.3f}, best {Y.max(1).mean():.3f}; split oracle "
              f"{boot(sp)[0]:+.3f} [{boot(sp)[1]:+.3f}, {boot(sp)[2]:+.3f}]")
        for nm, P in pred.items():
            ch = Y[np.arange(nW), P.argmax(1)]
            g_ = boot(ch - mean_)
            rk = [np.corrcoef(np.argsort(np.argsort(p)), np.argsort(np.argsort(y)))[0, 1] for p, y in zip(P, Y) if np.std(y) > 0 and np.std(p) > 0]
            print(f"  judge {nm:5s}: its choice {ch.mean():.3f}, gain over random {g_[0]:+.3f} [{g_[1]:+.3f}, {g_[2]:+.3f}], "
                  f"within-world Spearman {np.mean(rk):+.2f}")
        for nm in ("oo", "gg"):
            if nm in W[0]["scores"]:
                ch = np.array([w["real"][int(np.argmin(w["scores"][nm]))] for w in W]); g_ = boot(ch - mean_)
                print(f"  imagination {nm}: its choice {ch.mean():.3f}, gain over random {g_[0]:+.3f} [{g_[1]:+.3f}, {g_[2]:+.3f}]")
        # which features carry it: each one's within-world Spearman with success
        fr = []
        for j, nm in enumerate(NAMES):
            vals = [np.corrcoef(np.argsort(np.argsort(X[i, :, j])), np.argsort(np.argsort(Y[i])))[0, 1]
                    for i in range(nW) if np.std(X[i, :, j]) > 0 and np.std(Y[i]) > 0]
            fr.append((nm, np.mean(vals) if vals else float("nan"), len(vals)))
        print("  within-world Spearman of each feature with success: " + ", ".join(f"{a} {b:+.2f}" for a, b, n in fr if n >= 10))


if __name__ == "__main__":
    main()
