"""One MU, one life, many tasks (OBS 5.109): a single body-and-world model learned while living in pushing AND picking
worlds, then tested on each task's own CausalWorld protocols.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_life.py --tasks pushing,picking --out results/cw_life \\
      --mind_pushing '{...}' --mind_picking '{...}' [--practice 8] [--final 100]

The cube and the fingers obey the same physics in both tasks; only where the goal is differs (on the floor, in the air).
So one understanding should serve both: babbling with the innate grasp reflex (CausalWorld's own grasp program, OBS
5.105) teaches lifting and carrying, which pushing can use too (carry a cube off the wall, turn a held cube to the goal),
and pushing's experience of contact teaches picking. Each task keeps its own way of acting (`--mind_<task>`).

Learning happens only in space A (P10 / P10d of each task, seeds from 1,000,000); testing is each task's P0-P11, seeds
10,000*i + j as in cw_run2.py.
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu2 as M                                         # noqa: E402
import cw_pilot as P                                                           # noqa: E402
from cw_run2 import episode, metrics, Experience, HandBabble, TRACK, PROTOCOLS, TRAIN_SEED0   # noqa: E402
from cw_grip_play import grip_play                                             # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="pushing,picking")
    ap.add_argument("--out", default="results/cw_life")
    ap.add_argument("--workers", type=int, default=256, help="simulators for learning, per task")
    ap.add_argument("--final_epochs", type=int, default=30, help="a last, longer consolidation on the whole life")
    ap.add_argument("--track_every", type=int, default=3, help="track every n practice rounds (and after babbling, play)")
    ap.add_argument("--choose_pushing", default="", help="JSON list of candidate pushing minds, chosen after learning "
                    "on the tracking worlds (never the test seeds)")
    ap.add_argument("--explore", type=int, default=2)
    ap.add_argument("--grip_play", type=int, default=0, help="rounds of grip play in picking worlds after babbling: the "
                    "reflex grasps, then MU plays with its own grip (OBS 5.113)")
    ap.add_argument("--play", type=int, default=3)
    ap.add_argument("--practice", type=int, default=8)
    ap.add_argument("--final", type=int, default=100, help="test episodes per protocol per task (0 = learn only)")
    ap.add_argument("--reflex", type=float, default=0.05, help="babbling: chance per step of the grasp reflex")
    ap.add_argument("--careful", type=int, default=3, help="3 = CausalWorld's own grasp program as the reflex")
    ap.add_argument("--salience", type=float, default=0.5)
    ap.add_argument("--unroll", type=int, default=4)
    ap.add_argument("--world_h", type=int, default=512)
    ap.add_argument("--world_layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--compile", default="default")
    ap.add_argument("--model", default="", help="test only: a saved model instead of learning")
    ap.add_argument("--choice", default="", help="test only: a choice.json from a life (pushing's chosen mind)")
    for t in ("pushing", "picking"):
        ap.add_argument(f"--mind_{t}", default="{}", help=f"JSON: how MU acts in {t}")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    tasks = a.tasks.split(","); W = a.workers
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(*x):
        line = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    MK = {t: json.loads(getattr(a, f"mind_{t}", "{}") or "{}") for t in tasks}
    if a.model:
        m = M.load_model(a.model, dev); log("testing the saved model", a.model)
        if a.choice:
            MK["pushing"] = json.load(open(a.choice))["pushing"]
    else:
        m = M.BodyWorld(dz=M.DZ, split=True, world_h=a.world_h, world_layers=a.world_layers).to(dev)
        X = Experience(dev, M.DZ)
        pools = {t: CWPool(W, {"task_generator_id": t}, P.WORLD) for t in tasks}
        tracks = {t: CWPool(len(TRACK), {"task_generator_id": t}, P.WORLD) for t in tasks}
        log(f"tasks {tasks}: {W} learning + {len(TRACK)} tracking simulators each; device {dev}")
        seed_ctr = [TRAIN_SEED0]

        def names_seeds():
            s = list(range(seed_ctr[0], seed_ctr[0] + W)); seed_ctr[0] += W
            return ["P10" if i % 2 else "P10d" for i in range(W)], s

        def mind(t, E, **kw):
            return M.Mind(m, dev, E, compile=a.compile or None, **{**MK[t], **kw})

        hist = []

        def track(stage):
            for t in tasks:
                mi = mind(t, len(TRACK), feel=True, emotion=True)
                F, _ = episode(tracks[t], [n for n, _ in TRACK], [s for _, s in TRACK], lambda O: mi.act(O), mi.observe, bench=t)
                r = metrics(F)
                row = dict(stage=stage, task=t, data=len(X), track_last=float(r["last"][:64].mean()),
                           track_solved=float((r["last"][:64] > 0.9).mean()), p0_last=float(r["last"][64:].mean()))
                hist.append(row); json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
                log(f"[{stage}] {t:8s} data {len(X)} | tracking (64 space-A worlds): last fs {row['track_last']:.3f} "
                    f"(>0.9: {row['track_solved']:.2f}) | P0 last {row['p0_last']:.3f}")

        def learn(stage, seed, show=True):
            M.train(m, X.Z, X.D(), dev, epochs=12, log=log, seed=seed, salience=a.salience, unroll=a.unroll)
            if show:
                track(stage)

        t0 = time.time()                                                      # 1. babbling, with the grasp reflex
        for _ in range(a.explore):
            for t in tasks:
                n, s = names_seeds(); hb = HandBabble(W, rng, reflex=a.reflex, careful=a.careful); hb.pool = pools[t]
                _, d = episode(pools[t], n, s, hb, record=True, bench=t); X.add(d)
        log(f"babbled {len(X)} transitions in {time.time() - t0:.0f}s")
        if a.grip_play and "picking" in tasks:                                # 1b. MU plays with its own grip
            for _ in range(a.grip_play):
                n, s = names_seeds(); d, k = grip_play(pools["picking"], n, s, rng); X.add(d)
                log(f"grip play: {k} of {W} robots played with a held cube; {len(X)} transitions")
        M.train(m, X.Z, X.D(), dev, epochs=30, fresh=True, log=log, seed=a.seed); track("babble")
        for r in range(a.play):                                               # 2. curious play
            for t in tasks:
                mi = mind(t, W, feel=True, emotion=False, N=200, iters=3, elite=20); n, s = names_seeds()
                _, d = episode(pools[t], n, s, lambda O: mi.act(O, play=True, noise=0.003, rng=rng), mi.observe, record=True, bench=t)
                X.add(d)
            learn(f"play {r + 1}", a.seed + 1 + r, show=(r == a.play - 1))
        for r in range(a.practice):                                           # 3. practice
            for t in tasks:
                mi = mind(t, W, feel=True, emotion=True, N=250, iters=3, elite=25); n, s = names_seeds()
                _, d = episode(pools[t], n, s, lambda O: mi.act(O, noise=0.003, rng=rng), mi.observe, record=True, bench=t)
                X.add(d)
            learn(f"practice {r + 1}", a.seed + 100 + r, show=((r + 1) % a.track_every == 0 and r < a.practice - 1))
        if a.final_epochs:                                                    # 4. consolidation: the whole life, longer
            M.train(m, X.Z, X.D(), dev, epochs=a.final_epochs, log=log, seed=a.seed + 999, salience=a.salience,
                    unroll=a.unroll)
            track("consolidated")
        if a.choose_pushing and "pushing" in tasks:                           # 5. how to act, chosen on tracking worlds
            best = None
            for cand in json.loads(a.choose_pushing):
                mi = M.Mind(m, dev, len(TRACK), compile=a.compile or None, **cand)
                F, _ = episode(tracks["pushing"], [n for n, _ in TRACK], [s for _, s in TRACK], lambda O: mi.act(O),
                               mi.observe, bench="pushing")
                sc = float(metrics(F)["last"].mean()); log(f"   pushing candidate {sc:.3f}: {json.dumps(cand)}")
                if best is None or sc > best[0]:
                    best = (sc, cand)
            MK["pushing"] = best[1]; json.dump({"pushing": best[1], "score": best[0]}, open(os.path.join(a.out, "choice.json"), "w"))
            log(f"pushing will act as: {json.dumps(best[1])}")
        torch.save({"model": m.state_dict(), "dz": M.DZ, "split": True, "world_h": a.world_h,
                    "world_layers": a.world_layers, "Z": X.Z.detach().cpu()[:X.n_ep]},   # felt contexts: a life can go on
                   os.path.join(a.out, "model.pt"))
        np.savez_compressed(os.path.join(a.out, "experience.npz"), **X.D())
        for p in list(pools.values()) + list(tracks.values()):
            p.close()
        log("learned; model saved")
    if a.final <= 0:
        return
    for t in tasks:                                                           # 4. each task's own protocols
        pj = os.path.join(a.out, f"protocols_{t}.json")
        res = json.load(open(pj)) if os.path.exists(pj) else {"MU": {}}
        tp = CWPool(a.final, {"task_generator_id": t}, P.WORLD)
        for i, pr in enumerate(PROTOCOLS):
            if pr in res["MU"]:
                continue
            t0 = time.time(); mi = M.Mind(m, dev, a.final, compile=a.compile or None, **MK[t])
            F, _ = episode(tp, [pr] * a.final, [10_000 * i + j for j in range(a.final)], lambda O: mi.act(O), mi.observe, bench=t)
            r = metrics(F); res["MU"][pr] = {k: [float(x) for x in v] for k, v in r.items()}
            json.dump(res, open(pj, "w"))
            log(f"{t:8s} MU {pr:4s}: last fs {r['last'].mean():.3f} | full {r['full'].mean():.3f} | >0.9 {np.mean(r['last'] > 0.9):.2f}"
                f" | {time.time() - t0:.0f}s")
        tp.close()
        log(f"{t}: mean last fs {np.mean([np.mean(res['MU'][p]['last']) for p in PROTOCOLS]):.3f}")
    log("done")


if __name__ == "__main__":
    main()
