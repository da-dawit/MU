"""MU on CausalWorld — the pilot (OBS 5.84): explore, learn the body-and-world model, act by imagination, repeat.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_pilot.py [--rounds 4] [--explore 800] [--eval 32] [--out results/cw_pilot]

Pushing task, fingertip-target control (CausalWorld's end_effector_positions), 25 Hz (skip_frame 10), episodes of 10 s
(250 steps). Cube and goal positions vary per episode within CausalWorld's space A (do_intervention). Score: CausalWorld's
own fractional_success at the episode's last step (its main metric), averaged over the evaluation robots.
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu as M                                          # noqa: E402

TASK = {"task_generator_id": "pushing"}
WORLD = {"action_mode": "end_effector_positions", "skip_frame": 10, "normalize_actions": False,
         "normalize_observations": False, "enable_visualization": False}
EP = 250


def random_layout(rng, n):
    """Cube and goal positions within CausalWorld's space A (r <= 0.11 m, any angle; z = half the default size)."""
    out = []
    for _ in range(n):
        r1, r2 = 0.11 * np.sqrt(rng.uniform(0, 1, 2)); t1, t2 = rng.uniform(-np.pi, np.pi, 2)
        out.append({"tool_block": {"cylindrical_position": [float(r1), float(t1), 0.0325]},
                    "goal_block": {"cylindrical_position": [float(r2), float(t2), 0.0325]}})
    return out


def explore_action(O, rng):
    """Each fingertip wanders; with probability 0.6 it is pulled toward a random point on or around the cube."""
    tips = O[:, M.TIP].reshape(-1, 3, 3); cube = O[:, M.CPOS]
    tgt = tips + rng.normal(0, 0.01, tips.shape)
    pull = rng.uniform(0, 1, (len(O), 3)) < 0.6
    aim = cube[:, None, :] + rng.normal(0, 0.03, (len(O), 3, 3)); aim[..., 2] = rng.uniform(0.01, 0.07, (len(O), 3))
    step = np.clip(aim - tips, -M.STEP_MAX, M.STEP_MAX)
    tgt = np.where(pull[..., None], tips + step, tgt)
    return np.clip(tgt.reshape(len(O), 9), M.LOW, M.HIGH)


def run_episodes(pool, n_steps, policy, rng, record=True):
    O = pool.reset(); ok, O = pool.intervene(random_layout(rng, len(pool)))
    S, A, S2 = [], [], []; last = None
    for t in range(n_steps):
        Act = policy(O)
        O2, R, D, I = pool.step(Act)
        if record:
            S.append(M.dyn_state(O)); A.append(Act.astype(np.float32)); S2.append(M.dyn_state(O2))
        O = O2; last = I
    fs = np.array([i["fractional_success"] for i in last])
    return (np.concatenate(S), np.concatenate(A), np.concatenate(S2)) if record else None, fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--explore", type=int, default=800, help="exploration steps per robot (128 robots)")
    ap.add_argument("--eval", type=int, default=32)
    ap.add_argument("--workers", type=int, default=128)
    ap.add_argument("--out", default="results/cw_pilot")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); rng = np.random.default_rng(0); torch.manual_seed(0)
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    pool = CWPool(a.workers, TASK, WORLD); log(f"{a.workers} simulators up; device {dev}")
    data = [[], [], []]
    for chunk in range(a.explore // EP + 1):                                     # exploration in episodes of <= 250 steps
        n = min(EP, a.explore - chunk * EP)
        if n <= 0:
            break
        (S, A_, S2), _ = run_episodes(pool, n, lambda O: explore_action(O, rng), rng)
        for d, x in zip(data, (S, A_, S2)):
            d.append(x)
    S, A_, S2 = (np.concatenate(d) for d in data); log(f"explored {len(S)} transitions")
    model = M.Ensemble().to(dev)
    hist = []
    eval_pool = CWPool(a.eval, TASK, WORLD)
    _, fs0 = run_episodes(eval_pool, EP, lambda O: O[:, M.TIP].copy(), rng, record=False)     # a robot that does nothing
    log(f"baseline, doing nothing: fractional success mean {fs0.mean():.3f} (>0.9: {np.mean(fs0 > 0.9):.2f})")
    hist.append(dict(round=-1, policy="do nothing", fs_mean=float(fs0.mean()), success=float(np.mean(fs0 > 0.9))))
    for rnd in range(a.rounds):
        t0 = time.time()
        fit = M.train(model, S, A_, S2, dev, epochs=15 if rnd == 0 else 8, log=log, fresh=(rnd == 0)); t1 = time.time()
        imag = M.Imagination(model, dev)
        _, fs = run_episodes(eval_pool, EP, imag.plan, rng, record=False); t2 = time.time()
        log(f"round {rnd}: data {len(S)} | train {t1 - t0:.0f}s | imagination over {a.eval} robots x {EP} steps {t2 - t1:.0f}s | "
            f"fractional success mean {fs.mean():.3f} (>0.9: {np.mean(fs > 0.9):.2f}) median {np.median(fs):.3f}")
        hist.append(dict(round=rnd, data=int(len(S)), fs_mean=float(fs.mean()), success=float(np.mean(fs > 0.9)),
                         fit={k: float(v) for k, v in fit.items()}))
        json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
        if rnd < a.rounds - 1:                                                    # learn from acting by imagination
            imag2 = M.Imagination(model, dev, N=300, iters=3)
            noisy = lambda O: np.clip(imag2.plan(O) + rng.normal(0, 0.004, (len(O), 9)), M.LOW, M.HIGH)
            (S3, A3, S4), _ = run_episodes(pool, EP, noisy, rng)
            S, A_, S2 = np.concatenate([S, S3]), np.concatenate([A_, A3]), np.concatenate([S2, S4])
    torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))
    pool.close(); eval_pool.close(); log("done")


if __name__ == "__main__":
    main()
