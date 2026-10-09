"""How well does MU understand CausalWorld? Probes on a trained body-and-world model (OBS 5.87).

  PYTHONPATH=. /venv/main/bin/python scripts/cw_probe.py --model results/cw_mu2/model.pt [--n 128] [--out results/cw_mu2/probe.json]

MU acts by imagination in fresh worlds of space A (protocol P10) and of space B (P11, never seen in learning).
1. FEEL DECODES THE HIDDEN PHYSICS: ridge regression (5-fold) from the felt context MU inferred by the episode's end to
   the true cube mass, floor friction and finger-link mass (read from the simulator, never shown to MU). With a split
   felt context, the body half and the world half are decoded separately (knowing itself: which half knows what).
2. PREDICTING THE WORLD: open-loop prediction of the cube's position and orientation k = 1, 4, 12 steps ahead from the
   executed fingertip commands, in space A vs space B.
3. PREDICTING ITSELF: the imagined goal error of its plan 12 steps before the end vs the actual final error
   (Spearman rho) and fractional success.
"""
from __future__ import annotations

import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu as M1                                         # noqa: E402
from step1.external import cw_mu2 as M                                         # noqa: E402
import cw_pilot as P                                                           # noqa: E402

EP = 250


def hidden(st):
    links = [float(np.ravel(v["mass"])[0]) for k, v in st.items() if k.startswith("robot_finger_") and isinstance(v, dict)
             and "mass" in v]
    return {"cube mass": float(np.ravel(st["tool_block"]["mass"])[0]), "floor friction": float(np.ravel(st["floor_friction"])[0]),
            "finger mass": float(np.mean(links)) if links else float("nan")}


def ridge_cv(X, y, lam=1e-2, folds=5, seed=0):
    """Out-of-fold R^2 of a ridge regression from X to y."""
    n = len(y); idx = np.random.default_rng(seed).permutation(n); pred = np.zeros(n)
    for f in range(folds):
        te = idx[f::folds]; tr = np.setdiff1d(idx, te)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8; A = (X[tr] - mu) / sd; ym = y[tr].mean()
        w = np.linalg.solve(A.T @ A + lam * len(tr) * np.eye(A.shape[1]), A.T @ (y[tr] - ym))
        pred[te] = ((X[te] - mu) / sd) @ w + ym
    return float(1 - ((pred - y) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))


def ridge_acc(X, y, lam=1e-2, folds=5, seed=0):
    """Out-of-fold accuracy of a ridge classifier (targets 0/1, threshold 0.5)."""
    n = len(y); idx = np.random.default_rng(seed).permutation(n); pred = np.zeros(n)
    for f in range(folds):
        te = idx[f::folds]; tr = np.setdiff1d(idx, te)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8; A = (X[tr] - mu) / sd; ym = y[tr].mean()
        w = np.linalg.solve(A.T @ A + lam * len(tr) * np.eye(A.shape[1]), A.T @ (y[tr] - ym))
        pred[te] = ((X[te] - mu) / sd) @ w + ym
    return float(((pred > 0.5) == (y > 0.5)).mean())


def run_mixed(pool, mind, names, seeds):
    O = pool.protocol("pushing", names, seeds); mind.reset()
    for t in range(EP):
        act = mind.act(O); O2, _, _, _ = pool.step(act); mind.observe(O, act, O2); O = O2
    return {"z": mind.z().cpu().numpy()}


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def run(pool, mind, proto, seeds):
    O = pool.protocol("pushing", [proto] * len(pool), seeds)
    H = [hidden(s) for s in pool.call_all("state")]
    mind.reset(); S, A, S2, expect = [], [], [], []
    for t in range(EP):
        act = mind.act(O); O2, _, _, I = pool.step(act)
        mind.observe(O, act, O2); expect.append(mind.expect.cpu().numpy())
        S.append(M1.dyn_state(O)); A.append(act); S2.append(M1.dyn_state(O2)); O = O2
    fs = np.array([i["fractional_success"] for i in I])
    goal_err = np.linalg.norm(O[:, M1.CPOS] - O[:, M1.GPOS], axis=1)
    q = torch.as_tensor(O[:, M1.CQ]); g = torch.as_tensor(O[:, M1.GQ]); sym = torch.as_tensor(M.SYM)
    rot_err = np.degrees(M.sym_angle(q, g, sym).numpy())
    x, y, z_, w = O[:, M1.CQ].T                                   # how far from resting on a face: the angle between
    R2 = np.stack([2 * (x * z_ - w * y), 2 * (y * z_ + w * x), 1 - 2 * (x * x + y * y)], 1)   # up and the most vertical cube axis
    tilt = np.degrees(np.arccos(np.clip(np.abs(R2).max(1), 0, 1)))
    radius = np.linalg.norm(O[:, M1.CPOS][:, :2], axis=1)
    return dict(S=np.stack(S, 1), A=np.stack(A, 1), S2=np.stack(S2, 1), z=mind.z().cpu().numpy(), hidden=H, fs=fs,
                goal_err=goal_err, expect=np.stack(expect, 1), rot_err=rot_err, tilt=tilt, radius=radius)


def failures(d):
    """Why episodes end below 0.5 fractional success."""
    bad = d["fs"] < 0.5; n = int(bad.sum())
    if n == 0:
        return {"failed": 0}
    far = bad & (d["goal_err"] > 0.03); tipped = bad & (d["tilt"] > 20); wall = bad & (d["radius"] > 0.16)
    turned = bad & (d["goal_err"] <= 0.03) & (d["rot_err"] > 15) & ~tipped
    return {"failed": n, "share": float(bad.mean()), "far >3cm": int(far.sum()), "tipped >20deg": int(tipped.sum()),
            "near wall r>16cm": int(wall.sum()), "close but turned >15deg": int(turned.sum()),
            "median final err mm (failed)": float(np.median(d["goal_err"][bad]) * 1000),
            "median final err mm (all)": float(np.median(d["goal_err"]) * 1000),
            "median rot err deg (all)": float(np.median(d["rot_err"]))}


@torch.no_grad()
def open_loop(m, d, dev, ks=(1, 4, 12), starts=(20, 80, 140, 200)):
    """Cube position (mm) and orientation (deg, symmetric) error k steps ahead, the felt context held at its final value."""
    out = {}
    z = torch.as_tensor(d["z"], dtype=torch.float32, device=dev)
    sym = torch.as_tensor(M.SYM, device=dev)
    for k in ks:
        ep, eq = [], []
        for t0 in starts:
            s = torch.as_tensor(d["S"][:, t0], dtype=torch.float32, device=dev)[None].expand(m.k, -1, -1)
            for j in range(k):
                a = torch.as_tensor(d["A"][:, t0 + j], dtype=torch.float32, device=dev)[None].expand(m.k, -1, -1)
                s = m.step(s, a, z[None] if m.dz else None)
            true = torch.as_tensor(d["S2"][:, t0 + k - 1], dtype=torch.float32, device=dev)
            ep.append((s[..., M.D_CPOS].mean(0) - true[:, M.D_CPOS]).norm(dim=-1).cpu().numpy() * 1000)
            q = s[..., M.D_CQ].mean(0); q = q / q.norm(dim=-1, keepdim=True)
            eq.append(np.degrees(M.sym_angle(q, true[:, M.D_CQ], sym).cpu().numpy()))
        out[f"k={k}"] = {"pos mm": float(np.mean(ep)), "rot deg": float(np.mean(eq))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/cw_mu2/model.pt")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--out", default=None)
    ap.add_argument("--compile", default="default")
    ap.add_argument("--mind", default="{}", help="JSON keyword arguments for the Mind (how MU acts)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.model, map_location=dev)
    m = M.BodyWorld(dz=ck.get("dz", M.DZ), split=ck.get("split", False)).to(dev); m.load_state_dict(ck["model"]); m.eval()
    pool = CWPool(a.n, P.TASK, P.WORLD); res = {}
    for space, proto, s0 in (("A", "P10", 700_000), ("B", "P11", 800_000)):
        mind = M.Mind(m, dev, a.n, compile=a.compile or None, **json.loads(a.mind))
        d = run(pool, mind, proto, list(range(s0, s0 + a.n)))
        r = {"fs last": float(d["fs"].mean()), "failures": failures(d)}
        Hm = {k: np.array([h[k] for h in d["hidden"]]) for k in d["hidden"][0]}
        parts = {"z": slice(0, m.dz)}
        if m.split:
            parts = {"z body": slice(0, m.dzb), "z world": slice(m.dzb, m.dz)}
        for pn, sl in parts.items():
            for k, y in Hm.items():
                if np.isfinite(y).all() and y.std() > 0:
                    r[f"R2 {pn} -> {k}"] = ridge_cv(d["z"][:, sl], y)
        r["open loop"] = open_loop(m, d, dev)
        pred = d["expect"][:, -12]
        r["self: rho(imagined err, final err)"] = spearman(pred, d["goal_err"])
        r["self: rho(imagined err, -fs)"] = spearman(pred, -d["fs"])
        res[space] = r
        print(space, json.dumps(r, indent=1), flush=True)
    # knowing itself (U1b): which body is it, its own fingers (P10d) or light ones (P10)? Linear read-out of each half
    # of the felt context, 5-fold, after 64 + 64 episodes of space A
    mind = M.Mind(m, dev, a.n, compile=a.compile or None, **json.loads(a.mind))
    half = a.n // 2
    d = run_mixed(pool, mind, ["P10d"] * half + ["P10"] * (a.n - half), list(range(900_500, 900_500 + a.n)))
    y = np.array([0.0] * half + [1.0] * (a.n - half))
    parts = {"z body": slice(0, m.dzb), "z world": slice(m.dzb, m.dz)} if m.split else {"z": slice(0, m.dz)}
    res["own vs light body"] = {pn: ridge_acc(d["z"][:, sl], y) for pn, sl in parts.items()}
    print("own vs light body:", res["own vs light body"], flush=True)
    pool.close()
    out = a.out or os.path.join(os.path.dirname(a.model), "probe.json")
    json.dump(res, open(out, "w"), indent=1); print("saved", out)


if __name__ == "__main__":
    main()
