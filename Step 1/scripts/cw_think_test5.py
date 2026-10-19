"""MU-3, week 1 (math/18_mu_thinks.md, ADR-E55): predictions T1 (one-shot transfer by isomorphism) and T2 (towers by
composition) on CausalWorld's own worlds.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_think_test5.py --task pick_and_place \\
      --model results/cw_objects5/objworld7.pt --hand results/cw_objects5/hand7.pt \\
      --plays results/cw_objects5,results/cw_objects5/play2 [--protocols P0] [--final 20] [--out results/cw_think5]

MU's felt memory holds only its own lucky lifts from play (every play record in --plays: a block that rose 3 cm or
more, pinched by two or more fingers). Facing a task, MU-3 composes subgoals from the goals (core knowledge: supporters
first; supported goals placed, goals in the air held; carried over what stands in between), recalls felt lifts by
size, maps each onto the block by its structure (opposite faces stay opposite), imagines the candidates in the learned
world and hand models, and acts the best by events, steered by surprise and frustration.

Episodes last as long as CausalWorld's own default for the task (EPISODE). Reported per protocol (or D-world):
CausalWorld's last fractional success per world; whether the first attempt met its
subgoal (T1: at least 30% in pick-and-place and stacking2, where blind search scored 0); lift-offs; attempts; events.
Results: <out>/think_<task><tag>.json.

With --mind3 <life dir> (cw_think_life5): MU-3 with its body and the emotion grown in that life (cw_mind3). The body is
felt, never obeyed (TestBody: the hand is CausalWorld's, as the published agents' is), starting each test from the same
standard body. Arms: emotion (the acts its pooled committee is sure of, kappa --safe), fixed (the habit, with the same
body and feeling beside it), z_mean (the feeling held at the life's mean), z_shuffle (the feelings swapped between
robots). Without it: MU-3 alone, as before (--hold_i, --tilt_grip: cw_think's options; default MU-3 v8).
"""
from __future__ import annotations

import argparse, glob, json, os, pickle, sys, time
from collections import Counter
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_think as TK                                       # noqa: E402
from step1.external.cw_objects import objects                                   # noqa: E402
import cw_objplan_test5 as T                                                    # noqa: E402


EPISODE = {"pushing": 250, "picking": 250, "pick_and_place": 500, "stacking2": 500, "towers": 1250}
# CausalWorld's own episode length per task at 25 Hz (skip_frame 10), read from each task's default (2026-10-19,
# results/cw_think5/episode_lengths.txt): the time the published agents had. Other tasks: 250 steps.


def felt_memory(dirs, log, min_rise=0.03):
    """Every lucky lift in the play records under dirs (not their failed 'raised' play), or a felt memory saved
    before (a .pkl: MU's memory is its episodes, so it travels as they are; cw_think_life5 saves the one it lived
    with)."""
    if dirs.endswith(".pkl"):
        mem = pickle.load(open(dirs, "rb"))
        log(f"memory: {len(mem)} felt lifts from {dirs}")
        return mem
    mem = TK.Memory()
    for d in dirs.split(","):
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            z = np.load(f)
            if "tips2" not in z.files:
                continue
            eps = TK.lift_episodes(z["mov"], z["tips"], z["cmd"], n=64, ep_len=250, min_rise=min_rise,
                                   source=os.path.relpath(f))
            mem.write_all(eps)
            log(f"memory: {len(eps)} felt lifts from {os.path.relpath(f)}")
    return mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pick_and_place")
    ap.add_argument("--model", default="results/cw_objects5/objworld7.pt")
    ap.add_argument("--hand", default="results/cw_objects5/hand7.pt")
    ap.add_argument("--plays", default="results/cw_objects5,results/cw_objects5/play2")
    ap.add_argument("--protocols", default="P0")
    ap.add_argument("--final", type=int, default=20)
    ap.add_argument("--ep", type=int, default=0, help="steps per episode; 0: the task's own (EPISODE)")
    ap.add_argument("--imagine", type=int, default=1)
    ap.add_argument("--H", type=int, default=60)
    ap.add_argument("--out", default="results/cw_think5")
    ap.add_argument("--tag", default="")
    ap.add_argument("--mind3", default="", help="a MU-3 life's directory (mind3.pt): MU-3 with its body and emotion")
    ap.add_argument("--arm", default="emotion", choices=["emotion", "fixed", "z_mean", "z_shuffle"])
    ap.add_argument("--safe", type=float, default=2.0)
    ap.add_argument("--hold_i", type=float, default=None, help="cw_think's felt weight (default: the life's, else off)")
    ap.add_argument("--tilt_grip", type=int, default=None)
    a = ap.parse_args()
    a.ep = a.ep or EPISODE.get(a.task, 250)
    torch.set_num_threads(int(os.environ.get("MU3_THREADS", "2")))   # tiny CPU geometry: threads only contend (2026-10-19:
                                                                     # 24 threads a process made hard protocols crawl)
    from step1.external.cw_client import CWPool
    import cw_pilot as P
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    mem = felt_memory(a.plays, log)
    log(f"memory: {len(mem)} felt lifts in all; best rose {max((e.rise for e in mem.episodes), default=0) * 100:.0f} cm")
    wm = T.load_model(a.model, dev) if a.imagine else None
    hand = T.load_hand(a.hand, dev) if a.imagine else None
    ck = torch.load(os.path.join(a.mind3, "mind3.pt"), map_location=dev, weights_only=False) if a.mind3 else {}
    hold_i = a.hold_i if a.hold_i is not None else ck.get("hold_i", None)
    tilt_grip = (bool(a.tilt_grip) if a.tilt_grip is not None else ck.get("tilt_grip", None))
    if ck:
        from step1.external import cw_mind3 as M3
        from step1.external import cw_mu4 as M4
        aff = M3.load_affect3(ck, dev)
        bt = ck["body_task"]; bp = M4.BodyParams(**(bt[a.task] if a.task in bt else {**next(iter(bt.values())), "k_f": 0.01}))
        log(f"MU-3 with its body and emotion from {a.mind3}: arm {a.arm}, kappa {a.safe}, {aff.heads} heads; body {bp}")
    pool = CWPool(a.final, {"task_generator_id": a.task}, P.WORLD); lay = pool.describe()
    out_f = os.path.join(a.out, f"think_{a.task}{a.tag}.json")
    res = json.load(open(out_f)) if os.path.exists(out_f) else {}
    asked = a.protocols.split(",")
    worlds = ([p for p in asked if p in T.PROTOCOLS and not (a.task == "stacking2" and p == "P3")] if a.task in T.BENCH
              else [p for p in asked if p in T.GOALS] or T.GOALS[:1])
    for pr in worlds:
        if pr in res:
            continue
        t0 = time.time()
        seeds = ([10_000 * T.PROTOCOLS.index(pr) + j for j in range(a.final)] if pr in T.PROTOCOLS
                 else [3_000_000 + 1_000 * T.GOALS.index(pr) + j for j in range(a.final)])
        O = T.start(pool, lay, a.task, [pr] * a.final, seeds)
        ob = objects(O, lay)
        if ck:
            mind = M3.Mind3(wm, hand, mem, a.final, affect=aff, device=dev, fixed=a.arm == "fixed",
                            lesion=a.arm if a.arm.startswith("z_") else None, z_ref=ck.get("z_ref"), safe=a.safe,
                            explore=False, H=a.H, imagine_on=bool(a.imagine), rng=np.random.default_rng(0),
                            hold_i=hold_i, tilt_grip=tilt_grip)
            body = M3.TestBody(a.final, bp); body.standard()
        else:
            mind = TK.Thinker(wm, hand, mem, a.final, device=dev, H=a.H, imagine_on=bool(a.imagine),
                              rng=np.random.default_rng(0), hold_i=hold_i, tilt_grip=tilt_grip)
        mind.reset(ob)
        fs = np.zeros(a.final); n_calls = 0
        for t in range(a.ep):
            if ck:                                  # the body felt, the feeling formed, the acts chosen by it
                A = mind.act(ob, body.state(), body.age); n_calls += int(mind.call.sum())
                O, _, _, I, sense = pool.step(A, sense=True); ob2 = objects(O, lay)
                fs = np.array([i_.get("fractional_success", 0.0) for i_ in I], float)
                felt = body.step(M3.tip_obs(ob["tips"]), A, M3.tip_obs(ob2["tips"]), sense, fs.astype(np.float32),
                                 mind.think_now, call=mind.call)
                mind.observe(ob, A, ob2, felt=felt, sense=sense); ob = ob2
                continue
            O, _, _, I = pool.step(mind.act(ob)); ob = objects(O, lay)
            fs = np.array([i_.get("fractional_success", 0.0) for i_ in I], float)
        ev = Counter(e for w in range(a.final) for e in mind.events[w])
        res[pr] = dict(last=[float(x) for x in fs], first_try=[float(x) for x in mind.first_try],
                       lifted=[bool(x) for x in mind.lifted_once], attempts=[int(x) for x in mind.attempts],
                       max_rise=[float(x) for x in mind.max_rise], held_steps=[int(x) for x in mind.held_steps],
                       near_goal=[float(x) for x in mind.near_goal], events={k: int(v) for k, v in ev.items()})
        if ck:                                      # how often each act left the habit; what the body went through
            res[pr].update(departed=(mind.departed / max(mind.n_dec, 1)).mean(0).round(4).tolist(),
                           energy=[float(x) for x in body.e], wear=[float(x) for x in body.w.max(1)],
                           calls=n_calls, starved_steps=int(body.deaths))
        json.dump(res, open(out_f, "w"))
        ft = mind.first_try[mind.first_try >= 0]
        log(f"{a.task} think {pr:4s}: last fs {fs.mean():.3f} | lifted {mind.lifted_once.mean():.0%}, highest "
            f"{np.median(mind.max_rise) * 100:.1f} cm (median), held 3 cm up {np.median(mind.held_steps):.0f} steps, nearest the "
            f"goal {np.median(mind.near_goal) * 100:.1f} cm | first try met "
            f"{ft.mean() if len(ft) else float('nan'):.0%} of {len(ft)} | attempts {mind.attempts.mean():.1f} | {dict(ev)} | "
            f"{time.time() - t0:.0f}s")
    pool.close()
    done = [p for p in res if p in T.PROTOCOLS or p in T.GOALS]
    log(f"{a.task} think: mean last fs {np.mean([np.mean(res[p]['last']) for p in done]):.3f} over {len(done)}")


if __name__ == "__main__":
    main()
