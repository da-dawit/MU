"""Is a grip's outcome chance? (OBS 5.281; a diagnosis, recorded only.)

  PYTHONPATH=. /venv/main/bin/python scripts/probe_cw_chaos.py --life_dir results/cw5_practice_v2/lives/P_s0 \\
      --life 0 --model <models>/objworld.pt --hand <models>/hand.pt --out results/cw5_grasp/probe \\
      [--tasks picking,pick_and_place] [--groups 4] [--k 16] [--batches 4] [--tag _s0]

The choice probe (probe_cw_choice.py) found the real success of near-copies of one recalled grip (3% apart in
squeeze) as varied as that of different grips. Here each world is made k times over (the same seed and physics), and
the life's mind builds its candidates as think() does. Its first candidate is carried out in every copy:
- in the first half of the copies exactly as it is (the simulator's own noise: identical worlds, identical grip);
- in the second half with its squeeze changed by 0.1% to 0.8% (sensitivity to the smallest change).
Reported per task: the spread (SD) of the last fractional success over identical runs, and over the nudged ones,
against the spread over the mind's 16 different candidates (probe_cw_choice). Seeds 2,009,800 + 10,000 x life + ...
(met by nothing else). Writes <out>/chaos<tag>.json.
"""
from __future__ import annotations

import argparse, json, os, pickle, sys, time, zlib

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_think as TK                                       # noqa: E402
from step1.external.cw_objects import objects                                   # noqa: E402
import collect_objects5 as CL                                                   # noqa: E402
import cw_objplan_test5 as T                                                    # noqa: E402
from cw_think_test5 import EPISODE, gut_mind                                    # noqa: E402

SEED0 = 2_009_800


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--life_dir", required=True); ap.add_argument("--life", type=int, required=True)
    ap.add_argument("--hand", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, help="the life's world model (the mind sees the scene with it)")
    ap.add_argument("--tasks", default="picking,pick_and_place"); ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--k", type=int, default=16); ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(2)
    from step1.external.cw_client import CWPool
    import cw_pilot as P
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    hand = T.load_hand(a.hand, dev); mem = pickle.load(open(os.path.join(a.life_dir, "felt_memory.pkl"), "rb"))
    wm = T.load_model(a.model, dev)
    n = a.groups * a.k; half = a.k // 2
    nudge = np.linspace(0.001, 0.008, a.k - half)                    # the second half's squeeze changes (share)
    res = dict(life_dir=a.life_dir, k=a.k, nudge=nudge.tolist(), tasks={})
    for task in a.tasks.split(","):
        pool = CWPool(n, {"task_generator_id": task}, P.WORLD); lay = pool.describe(); ep_len = EPISODE.get(task, 250)
        rng = np.random.default_rng(9850 + 100 * a.life + zlib.crc32(task.encode()) % 1000); worlds = []
        for b in range(a.batches):
            t0 = time.time()
            gseeds = [SEED0 + 10_000 * a.life + b * a.groups + g for g in range(a.groups)]
            seeds = [gseeds[i // a.k] for i in range(n)]
            names_w = ["P10d" if (i // a.k) % 2 else "P10" for i in range(n)]
            O = T.start(pool, lay, task, names_w, seeds)
            draws = CL.physics_draws(lay, a.groups, rng, ["A"] * a.groups)
            ok, O2 = pool.intervene_subset(list(range(n)), [draws[i // a.k] for i in range(n)])
            O = np.where(np.asarray(ok, bool)[:, None], O2, O) if O2 is not None else O
            ob = objects(O, lay)
            mind, _ = gut_mind(a.life_dir, wm, hand, mem, n, device=dev, task=task, imagine_on=False)
            mind.rng = np.random.default_rng(b); mind.reset(ob)
            cap = {}
            mind._taught = lambda ws, rows, score, imagined: cap.update(ws=np.asarray(ws), rows=rows)
            mind.think(ob, [g * a.k for g in range(a.groups)])
            if not cap:
                continue
            ws, rows = cap["ws"], cap["rows"]
            first = {g: int(np.flatnonzero(ws == g * a.k)[0]) for g in range(a.groups) if (ws == g * a.k).any()}
            body = TK.Thinker(None, hand, mem, n, device=dev, imagine_on=False, rng=np.random.default_rng(0))
            body.reset(ob); body.think = lambda ob_, ws_: None; body._may_rethink = lambda w_: False
            ps, sgs, slots = [], [], []
            for g, i in first.items():
                for j in range(a.k):
                    p = dict(rows[i][2])
                    if j >= half:
                        p["depth"] = float(p["depth"]) * (1 + nudge[j - half])
                    ps.append(p); sgs.append(rows[i][1]); slots.append(g * a.k + j)
            Pb = body._plan(ps, sgs)
            for c, s_ in enumerate(slots):
                body._adopt(s_, Pb, c, ob)
            for s_ in set(range(n)) - set(slots):
                body.idle[s_] = True
            fs = np.zeros(n); zs = np.zeros(n)
            for t in range(ep_len):
                O, _, _, I = pool.step(np.asarray(body.act(ob), np.float32).reshape(n, 9)); ob = objects(O, lay)
                fs = np.array([i_.get("fractional_success", 0.0) for i_ in I], float)
            for g in first:
                r = fs[g * a.k:(g + 1) * a.k]
                worlds.append(dict(seed=gseeds[g], same=r[:half].round(5).tolist(), nudged=r[half:].round(5).tolist(),
                                   depth=float(rows[first[g]][2]["depth"])))
            log(f"{task} batch {b + 1}/{a.batches}: identical copies' SD "
                f"{np.mean([np.std(w['same']) for w in worlds[-len(first):]]):.4f}, nudged "
                f"{np.mean([np.std(w['nudged']) for w in worlds[-len(first):]]):.4f} ({time.time() - t0:.0f}s)")
        pool.close()
        sd_same = [float(np.std(w["same"])) for w in worlds]; sd_n = [float(np.std(w["nudged"])) for w in worlds]
        exact = float(np.mean([np.ptp(w["same"]) < 1e-6 for w in worlds]))
        res["tasks"][task] = dict(worlds=worlds, sd_same=float(np.mean(sd_same)), sd_nudged=float(np.mean(sd_n)),
                                  identical_all_equal=exact)
        log(f"{task}: {len(worlds)} worlds; identical runs give the same success in {exact:.2f} of worlds; mean SD "
            f"identical {np.mean(sd_same):.4f}, nudged by 0.1-0.8% {np.mean(sd_n):.4f}")
        json.dump(res, open(os.path.join(a.out, f"chaos{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
