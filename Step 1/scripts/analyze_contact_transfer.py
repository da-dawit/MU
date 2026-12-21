"""Does what a grip does to the block carry across tasks? (OBS 5.288; from saved records, nothing simulated.)

  python scripts/analyze_contact_transfer.py [results/box_f]

Each life's grasping play holds one random grip per world and episode. Each try's grip is estimated from the record, at
the first steps of the lift (cw_think.controller: lead = 2 x rate; the inward command = squeeze x grip, grip = 1 + 0.5
lead / 1 cm): height on the face, squeeze, pace, place along the face, a third finger. A single scale for squeeze and
one for pace set their medians to play's draws (0.95 cm, 3.16 mm). Its felt outcome: steady if the block left its rest by
5 mm and in the next 40 steps did not twist past 20 degrees, slide 1 cm in the grip or fall back to its rest. A judge of
the 25 nearest tries, from the other three tasks (no task name, no score), is scored on the held-out task's play (AUC)
and by its choice among MU's own 16 candidates there (deliberate practice, really carried out), against a random choice;
candidates the judge values equally are averaged, so ties favour none.
"""
from __future__ import annotations

import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_three_parts as A                                                 # noqa: E402

TIP_R, LIFTOFF, WINDOW = 0.010, 0.005, 40
COLS = [A.N.index(x) for x in ("h", "depth_cm", "rate_mm", "lat", "third")]


def yaw(q):
    return np.arctan2(2 * (q[..., 3] * q[..., 2] + q[..., 0] * q[..., 1]), 1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2))


def tilt_deg(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    v = np.stack([np.abs(2 * (x * z - w * y)), np.abs(2 * (y * z + w * x)), np.abs(1 - 2 * (x * x + y * y))], -1).max(-1)
    return np.degrees(np.arccos(np.clip(v, -1, 1)))


def one_try(M, tips, cmd):
    """(height, inward command, lead, place, third, steady) of one world's episode, or None if no grip was made."""
    ep = len(M); rest = M[0, :, 5]; up = M[:, :, 5] > rest + LIFTOFF
    first = np.where(up.any(0), up.argmax(0), ep); best = None
    for b in np.argsort(first):
        c, half = M[:, b, 3:6], M[:, b, 0:3] / 2; th = yaw(M[:, b, 6:10]); cs, sn = np.cos(th), np.sin(th)
        rel = tips - c[:, None]
        rx, ry = cs[:, None] * rel[..., 0] + sn[:, None] * rel[..., 1], -sn[:, None] * rel[..., 0] + cs[:, None] * rel[..., 1]
        R = np.stack([rx, ry, rel[..., 2]], -1); sd = (np.abs(R) - half[:, None]).max(-1); touch = sd < TIP_R + 0.004
        two = touch.sum(1) >= 2
        if two.any():
            best = (b, R, touch, two.argmax(), cs, sn, half); break
    if best is None:
        return None
    b, R, touch, tc, cs, sn, half = best
    use = touch[tc:min(tc + 5, ep)].any(0)
    z_cmd = cmd[:, use, 2].mean(1); after = np.flatnonzero((z_cmd > 0.0015) & (np.arange(ep) >= tc))
    if not len(after):
        return None
    tl = after[0]; s = slice(tl, min(tl + 3, ep)); lead = float(np.median(z_cmd[s]))
    Rt = R[tl]; f = np.flatnonzero(use); hs = half[tl]
    nx = np.abs(Rt[f, 0]) / hs[0] > np.abs(Rt[f, 1]) / hs[1]
    h = float(np.mean(Rt[f, 2] / hs[2]))
    lat = float(np.mean(np.where(nx, np.abs(Rt[f, 1]) / hs[1], np.abs(Rt[f, 0]) / hs[0])))
    cx = cs[tl] * cmd[s, :, 0] + sn[tl] * cmd[s, :, 1]; cy = -sn[tl] * cmd[s, :, 0] + cs[tl] * cmd[s, :, 1]
    inx, iny = -np.sign(Rt[:, 0]) * cx, -np.sign(Rt[:, 1]) * cy
    inward = np.where(nx, inx[:, f], iny[:, f])
    press = float(np.median(np.sort(inward.mean(0))[-2:])) / (1 + 0.5 * lead / 0.01)
    t0 = first[b]; steady = False
    if t0 < ep:
        w = slice(t0, min(t0 + WINDOW, ep)); z = M[w, b, 5]
        rel_h = z - tips[w][:, use, 2].mean(1)
        steady = bool(tilt_deg(M[w, b, 6:10]).max() <= 20 and rel_h[0] - rel_h.min() <= 0.01 and z[5:].min(initial=np.inf) >= rest[b] + 0.002)
    return h, press, lead / 2, lat, float(use.sum() >= 3), steady


def tries(path, n=64, ep=250):
    z = np.load(path); mov, tips, cmd = z["mov"], z["tips"], z["cmd"]; E = len(mov) // (n * ep)
    mov = mov.reshape(E, ep, n, mov.shape[1], 16); tips = tips.reshape(E, ep, n, 3, 3); cmd = cmd.reshape(E, ep, n, 3, 3)
    out = [one_try(mov[e, :, w], tips[e, :, w], cmd[e, :, w]) for e in range(E) for w in range(n)]
    return np.array([o for o in out if o is not None], float), E * n


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan")


def recorded(root, tag="_felt"):
    """OBS 5.290: the same test on what was truly recorded: each candidate's true plan and felt outcome (probe_cw_choice
    --scene, w["felt"]). A judge from the other three tasks' candidates, no name and no score, chooses in the fourth."""
    import json
    res = {t: dict(other=[], steady=[]) for t in A.TASKS}
    for s in range(5):
        f = os.path.join(root, "cw5_felt", "probe", f"choice{tag}_s{s}.json")
        if not os.path.exists(f):
            continue
        d = json.load(open(f)); X, S, Y = {}, {}, {}
        for t in A.TASKS:
            W = [w for w in d["tasks"].get(t, {}).get("worlds", []) if "felt" in w and len(w["real"]) == 16]
            X[t] = np.array([[[w["h"][j], w["depth"][j] * 100, w["rate"][j] * 1000,
                               float(np.mean(np.abs(np.asarray(g["lat"])[np.asarray(g["use"], bool)]))), float(sum(g["use"]) >= 3)]
                              for j, g in enumerate(w["grips"])] for w in W], float)
            S[t] = np.array([[float(x["steady"]) for x in w["felt"]] for w in W], float); Y[t] = np.array([w["real"] for w in W], float)
        for t in A.TASKS:
            Xo = np.concatenate([X[u].reshape(-1, 5) for u in A.TASKS if u != t]); yo = np.concatenate([S[u].reshape(-1) for u in A.TASKS if u != t])
            P = A.knn(Xo, yo, X[t].reshape(-1, 5)).reshape(-1, 16)
            res[t]["other"].append(np.array([Y[t][i, P[i] >= P[i].max() - 1e-9].mean() - Y[t][i].mean() for i in range(len(P))]))
            res[t]["steady"].append(S[t].mean())
    print("recorded: judge from the other tasks' true plans and felt outcomes, gain over a random choice")
    for t in A.TASKS:
        if res[t]["other"]:
            print(f"  {t:15s} steady {np.mean(res[t]['steady']):.2f} | {A.show(np.concatenate(res[t]['other']))}")


def main():
    if "--recorded" in sys.argv:
        return recorded(sys.argv[1] if not sys.argv[1].startswith("--") else "results/box_f")
    root = sys.argv[1] if len(sys.argv) > 1 else "results/box_f"
    probe = os.path.join(root, "cw5_grasp", "probe")
    files = [os.path.join(probe, "choice_scene_s0.json")] + [os.path.join(probe, f"choice_dp_s{s}.json") for s in range(1, 5)]
    res = {t: dict(own_auc=[], other_auc=[], own=[], other=[], steady=[], made=[]) for t in A.TASKS}
    pct = []
    for s, f in enumerate(files):
        L = A.life_data(f); T = {}
        for t in A.TASKS:
            a, total = tries(os.path.join(root, "cw5_grasp", "grasp", f"G_s{s}", f"{t}.npz")); T[t] = a
            res[t]["made"].append(len(a) / total); res[t]["steady"].append(a[:, 5].mean())
        lifted = np.concatenate([T[t] for t in A.TASKS])
        kd, kr = 0.949 / max(np.median(lifted[:, 1]) * 100, 1e-6), 3.16 / max(np.median(lifted[:, 2]) * 1000, 1e-6)
        X_ = {t: np.stack([T[t][:, 0], T[t][:, 1] * 100 * kd, T[t][:, 2] * 1000 * kr, T[t][:, 3], T[t][:, 4]], 1) for t in A.TASKS}
        if s == 0:
            pct = {n_: np.round(np.percentile(np.concatenate(list(X_.values()))[:, i], [10, 50, 90]), 2).tolist()
                   for i, n_ in enumerate(("height", "squeeze cm", "pace mm", "place"))}
        for t in A.TASKS:
            X, y = X_[t], T[t][:, 5]
            Xo = np.concatenate([X_[u] for u in A.TASKS if u != t]); yo = np.concatenate([T[u][:, 5] for u in A.TASKS if u != t])
            res[t]["other_auc"].append(auc(y, A.knn(Xo, yo, X)))
            fold = np.arange(len(y)) % 5; np.random.default_rng(s).shuffle(fold); p = np.zeros(len(y))
            for k in range(5):
                p[fold == k] = A.knn(X[fold != k], y[fold != k], X[fold == k])
            res[t]["own_auc"].append(auc(y, p))
            Xc, Yc = L[t]; Q = Xc[..., COLS].reshape(-1, len(COLS))
            for name, (a_, b_) in (("other", (Xo, yo)), ("own", (X, y))):
                P = A.knn(a_, b_, Q).reshape(-1, 16)
                res[t][name].append(np.array([Yc[i, P[i] >= P[i].max() - 1e-9].mean() - Yc[i].mean() for i in range(len(Yc))]))
        print(f"life {s} read", flush=True)
    print("\nthe estimated grips (10th, 50th, 90th percentile; play's draws: height 0.15-0.6, squeeze 0.3-3 cm, pace 1-10 mm):", pct)
    print("\ntask            grips made  steady | AUC own task  AUC other tasks | choice, judge from own play      choice, judge from OTHER TASKS")
    for t in A.TASKS:
        r = res[t]
        print(f"{t:15s} {np.mean(r['made']):9.2f} {np.mean(r['steady']):7.2f} | {np.nanmean(r['own_auc']):12.3f} {np.nanmean(r['other_auc']):16.3f} | "
              f"{A.show(np.concatenate(r['own'])):32s} {A.show(np.concatenate(r['other']))}")


if __name__ == "__main__":
    main()
