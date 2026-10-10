"""MU plays with its own grip (OBS 5.113): experience of holding and lifting in MU's own command space.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_grip_play.py --out results/cw_grip_play/play.npz [--n 256 --rounds 2]

The plan-grid probe showed MU's model learned lifting only from its innate reflex's commands (CausalWorld's grasp
program) and is wrong about MU's own grip synergy: steady grip-and-lift commands lift a held cube up to 10 cm in 30
steps, but the model imagines a third of that, or nonsense. An infant explores an object its grasp reflex caught with
its own movements; so does MU. In picking worlds (half P10, half P10d, as in the life) the reflex grasps; three steps
into its rise MU takes over and plays: a steady command in its own grip synergy (grip set-point 0-14 mm, rise -4..12 mm
per step, a small sideways move and twist, sometimes a release), held 8-20 steps, then another. Every transition of
the episode is recorded, as in the life (S, A, S2, EP), for consolidation with the life's experience.
"""
from __future__ import annotations

import argparse, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu as M1                                         # noqa: E402
from step1.external import cw_mu2 as M                                         # noqa: E402
import cw_pilot as P                                                           # noqa: E402
from cw_run2 import HandBabble                                                 # noqa: E402

EP = 250


def sample_cmd(rng, k):
    p = np.zeros((k, 14), np.float32)
    p[:, 4] = rng.uniform(0.0, 0.014, k)                                       # grip set-point
    p[:, 2] = rng.uniform(-0.004, 0.012, k)                                    # rise per step
    p[:, 0:2] = rng.normal(0, 0.003, (k, 2))                                   # a small sideways move
    p[:, 3] = rng.normal(0, 0.05, k)                                           # a small twist
    let_go = rng.uniform(0, 1, k) < 0.1                                        # sometimes a release
    p[let_go, 4] = -0.006
    return p


def grip_play(pool, names, seeds, rng, bench="picking"):
    """One round of grip play in `pool` (one episode per simulator): the reflex grasps; three steps into its rise, MU
    plays with steady commands in its own grip synergy. Returns (S, A, S2) arrays (E, T, ...) for Experience.add, and
    how many robots played with a held cube."""
    n = len(pool); O = pool.protocol(bench, names, seeds)
    hb = HandBabble(n, rng, reflex=0.1, careful=3); hb.pool = pool
    since = np.full(n, -1); playing = np.zeros(n, bool); cmd = np.zeros((n, 14), np.float32); left = np.zeros(n, int)
    s_l, a_l, s2_l = [], [], []
    for t in range(EP):
        act = hb(O)
        lifting = getattr(hb, "lib_phase", np.full(n, -1)) == 2
        since = np.where(lifting & (since < 0), t, since)
        playing |= (since >= 0) & (t - since >= 3)
        new = playing & (left <= 0)
        if new.any():
            cmd[new] = sample_cmd(rng, int(new.sum())); left[new] = rng.integers(8, 21, int(new.sum()))
        if playing.any():
            idx = np.nonzero(playing)[0]
            mv = M.synergy_moves(torch.as_tensor(M1.dyn_state(O)[idx]), torch.as_tensor(cmd[idx]), True).numpy()
            act[idx] = np.clip(O[idx][:, M1.TIP] + mv, M1.LOW, M1.HIGH)
            left[idx] -= 1
        O2, _, _, _ = pool.step(act)
        s_l.append(M1.dyn_state(O)); a_l.append(act.astype(np.float32)); s2_l.append(M1.dyn_state(O2)); O = O2
    return tuple(np.stack(x, 1) for x in (s_l, a_l, s2_l)), int(playing.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/cw_grip_play/play.npz")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=2_000_000)
    a = ap.parse_args(); os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rng = np.random.default_rng(5); n = a.n
    pool = CWPool(n, {"task_generator_id": "picking"}, P.WORLD)
    S, A, S2, EPI = [], [], [], []; held_steps = 0; t0 = time.time()
    for r in range(a.rounds):
        names = ["P10" if i % 2 else "P10d" for i in range(n)]
        O = pool.protocol("picking", names, list(range(a.seed0 + r * n, a.seed0 + (r + 1) * n)))
        hb = HandBabble(n, rng, reflex=0.1, careful=3); hb.pool = pool
        since = np.full(n, -1); playing = np.zeros(n, bool); cmd = np.zeros((n, 14), np.float32); left = np.zeros(n, int)
        s_l, a_l, s2_l = [], [], []
        for t in range(EP):
            act = hb(O)
            lifting = getattr(hb, "lib_phase", np.full(n, -1)) == 2
            since = np.where(lifting & (since < 0), t, since)
            playing |= (since >= 0) & (t - since >= 3)
            new = playing & (left <= 0)
            if new.any():
                cmd[new] = sample_cmd(rng, int(new.sum())); left[new] = rng.integers(8, 21, int(new.sum()))
            if playing.any():
                idx = np.nonzero(playing)[0]
                s = torch.as_tensor(M1.dyn_state(O)[idx])
                mv = M.synergy_moves(s, torch.as_tensor(cmd[idx]), True).numpy()
                act[idx] = np.clip(O[idx][:, M1.TIP] + mv, M1.LOW, M1.HIGH)
                left[idx] -= 1
                held_steps += int((O[idx, M1.CPOS][:, 2] - O[idx, M1.CSIZE][:, 0] / 2 > 0.01).sum())
            O2, _, _, _ = pool.step(act)
            s_l.append(M1.dyn_state(O)); a_l.append(act.astype(np.float32)); s2_l.append(M1.dyn_state(O2)); O = O2
        s_l, a_l, s2_l = (np.stack(x, 1) for x in (s_l, a_l, s2_l))             # (n, T, ...)
        S.append(s_l.reshape(n * EP, -1)); A.append(a_l.reshape(n * EP, -1)); S2.append(s2_l.reshape(n * EP, -1))
        EPI.append(np.repeat(np.arange(r * n, (r + 1) * n), EP))
        print(f"round {r + 1}: {int(playing.sum())} of {n} robots played with a held cube; "
              f"{held_steps} robot-steps with the cube 1 cm or more up so far; {time.time() - t0:.0f}s", flush=True)
    pool.close()
    np.savez_compressed(a.out, S=np.concatenate(S).astype(np.float32), A=np.concatenate(A).astype(np.float32),
                        S2=np.concatenate(S2).astype(np.float32), EP=np.concatenate(EPI))
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
