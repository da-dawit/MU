"""MU lives in worlds it never saw, learning as it goes; emotion gates what is written (OBS 5.97).

  PYTHONPATH=. /venv/main/bin/python scripts/cw_live.py --model results/cw_mu2/model.pt --out results/cw_live [--mind '{...}']
      [--choice results/cw_life/choice.json] [--arms emotion]   (one arm per process: arms can run side by side)

IDEA.md: "Emotion acts as neuromodulation, gating how strongly experience is written." After learning in space A, MU
lives through `--episodes` episodes of CausalWorld's never-seen space B (protocol P11: positions or sizes, masses,
frictions and the fingers' own masses all from B), `--robots` robots in parallel, the same worlds for every arm.
After each episode the world model is updated online from that episode's experience:
  static       no online learning (what the protocol test measures)
  uniform      `--steps` gradient steps over the episode's experience, every experience alike
  emotion      the same number of steps, each experience weighted by its surprise ** `--alpha` (prediction error
               beyond the model's own expected error, as felt while acting)
Then all arms are scored back in space A (P10, fresh worlds): did learning in B cost what was known (forgetting)?
Reported per episode: mean last fractional success; life-long mean (AUC); space-A score after the life.
"""
from __future__ import annotations

import argparse, copy, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu2 as M                                         # noqa: E402
import cw_pilot as P                                                           # noqa: E402
from cw_run2 import episode, metrics                                           # noqa: E402


def surprise_of(m, S, A, S2, z, dev, chunk=65536):
    """Per-transition surprise: log of the squared error over the model's predictive variance (as in Mind.observe)."""
    out = []
    with torch.no_grad():
        for i in range(0, len(S), chunk):
            s, a, s2 = (torch.as_tensor(x[i:i + chunk], dtype=torch.float32, device=dev)[None] for x in (S, A, S2))
            zz = torch.as_tensor(z[i:i + chunk], dtype=torch.float32, device=dev)[None] if m.dz else None
            _, _, (mb, lb, yb), (mw, lw, yw) = m.nll(s, a, s2, zz, reduce=False)
            sur = []
            for mu, lv, y in ((mb, lb, yb), (mw, lw, yw)):
                var = lv.exp().mean(0) + mu.var(0)
                sur.append(torch.log((((mu.mean(0) - y[0]) ** 2) / var).mean(-1) + 1e-6))
            out.append(torch.maximum(*sur).cpu().numpy())
    return np.concatenate(out)


def online_update(m, S, A, S2, z, dev, steps, weights=None, batch=1024, lr=2e-4, replay=None, replay_frac=0.5):
    """A few Adam steps of the Gaussian likelihood on one episode's experience (z: the felt context MU inferred).
    replay: the life's own experience (dict of GPU tensors S, A, S2): each batch is then replay_frac old experience
    (felt context 0: the life's per-episode contexts are not kept) and the rest new, so learning the new world does not
    overwrite the old one (OBS 5.113: without it, living MU forgot)."""
    opt = torch.optim.Adam(m.parameters(), lr=lr); n = len(S)
    p = None if weights is None else (weights / weights.sum())
    rng = np.random.default_rng(len(S))
    T = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
    s, a, s2, zz = T(S), T(A), T(S2), T(z)
    nb = batch - (int(batch * replay_frac) if replay is not None else 0)
    for _ in range(steps):
        idx = torch.as_tensor(np.stack([rng.choice(n, nb, p=p) for _ in range(m.k)]), device=dev)
        loss = m.nll(s[idx], a[idx], s2[idx], zz[idx] if m.dz else None)
        if replay is not None and nb < batch:
            r = torch.as_tensor(rng.integers(0, len(replay["S"]), (m.k, batch - nb)), device=dev)
            z0 = torch.zeros(m.k, batch - nb, m.dz, device=dev) if m.dz else None
            loss = (nb * loss + (batch - nb) * m.nll(replay["S"][r], replay["A"][r], replay["S2"][r], z0)) / batch
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/cw_mu2/model.pt")
    ap.add_argument("--out", default="results/cw_live")
    ap.add_argument("--task", default="pushing")
    ap.add_argument("--robots", type=int, default=64)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--arms", default="static,uniform,emotion")
    ap.add_argument("--mind", default="{}")
    ap.add_argument("--choice", default="", help="a life's choice.json: act as that life chose (overrides --mind)")
    ap.add_argument("--compile", default="default")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--replay", default="", help="the life's experience.npz: replay it alongside the new (OBS 5.113)")
    ap.add_argument("--replay_frac", type=float, default=0.5)
    ap.add_argument("--tag", default="", help="suffix for the results file (arms run with different settings)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    base = M.load_model(a.model, dev)
    mk = json.load(open(a.choice))[a.task] if a.choice else json.loads(a.mind)
    pool = CWPool(a.robots, {"task_generator_id": a.task}, P.WORLD)
    rf = os.path.join(a.out, f"live_{a.arms.replace(',', '_')}{a.tag}.json"); res = {}
    rep = None
    if a.replay:
        D = np.load(a.replay)
        rep = {k: torch.as_tensor(D[k], dtype=torch.float32, device=dev) for k in ("S", "A", "S2")}
    for arm in a.arms.split(","):
        m = copy.deepcopy(base); life, per_robot = [], []; t0 = time.time()
        for e in range(a.episodes):
            seeds = [3_000_000 + e * 1000 + j for j in range(a.robots)]          # the same worlds for every arm
            mind = M.Mind(m, dev, a.robots, compile=a.compile or None, **mk)
            F, d = episode(pool, ["P11"] * a.robots, seeds, lambda O: mind.act(O), mind.observe, record=True, bench=a.task)
            life.append(float(F[:, -1].mean())); per_robot.append([float(x) for x in F[:, -1]])
            if arm != "static":
                S, A_, S2 = (x.reshape(-1, x.shape[-1]) for x in d)
                z = np.repeat(mind.z().cpu().numpy(), d[0].shape[1], 0)
                w = None
                if arm == "emotion":
                    sur = surprise_of(m, S, A_, S2, z, dev)
                    w = np.clip(sur - sur.min(), 0, None).astype(np.float64) ** a.alpha + 1e-6
                online_update(m, S, A_, S2, z, dev, a.steps, w, lr=a.lr, replay=rep, replay_frac=a.replay_frac)
            print(f"{arm:8s} episode {e + 1}: last fs {life[-1]:.3f} | {time.time() - t0:.0f}s", flush=True)
        mind = M.Mind(m, dev, a.robots, compile=a.compile or None, **mk)         # back home: space A, fresh worlds
        F, _ = episode(pool, ["P10"] * a.robots, [3_900_000 + j for j in range(a.robots)], lambda O: mind.act(O),
                       mind.observe, bench=a.task)
        res[arm] = {"life": life, "life_mean": float(np.mean(life)), "space A after": float(F[:, -1].mean()),
                    "per_robot": per_robot, "space A after per_robot": [float(x) for x in F[:, -1]]}
        print(f"{arm:8s} life mean {res[arm]['life_mean']:.3f} | space A after {res[arm]['space A after']:.3f}", flush=True)
        json.dump(res, open(rf, "w"), indent=1)
    pool.close()


if __name__ == "__main__":
    main()
