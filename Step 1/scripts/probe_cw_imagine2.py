"""Does MU's imagination foresee what its own grips do? (OBS 5.281; a diagnosis and the grasping play's gate.)

  PYTHONPATH=. /venv/main/bin/python scripts/probe_cw_imagine2.py --hand <models>/hand.pt \\
      --models <old>/objworld.pt,<new>/objworld.pt --names old,new --life 0 --out results/cw5_grasp/probe \\
      [--tasks picking,pick_and_place] [--n 64] [--reps 2] [--H 150] [--tag _s0] [--hands <h1>,<h2>,..]

Per world, one grip drawn as grasping play draws them (play_cw_grasp.random_grip), on worlds no play, life or test has
met: seeds 2,009,000 + 10,000 x life + rep x n + world, P10 and P10d with space A's physics drawn anew, as play's.
Each model imagines the grip for H steps as Thinker.think does (cw_think.imagine with the life's hand model, from the
present, the controller in the loop); then MU's body carries it out in the simulator for H steps, with the reflexes the
environment switches on and no thinking again. Per model, over grips:
- lift foreseen: the share of grips imagined to lift (the block 5 mm above its rest at some step: imagine's own test)
  among those the body lifted, among those it did not, and their mean (balanced accuracy);
- ranking: how well the imagined final distance of the block to its subgoal ranks the real one (Spearman);
- the imagined and the real highest rise (cm);
with bootstrap CIs over grips (2,000 resamples), and each model's difference from the first on the same grips.
--hands (one a model, empty for --hand): the hand model each model imagines with; the body is always --hand's.
Writes <out>/imagine2<tag>.json.
"""
from __future__ import annotations

import argparse, json, math, os, sys, time, zlib

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_think as TK                                       # noqa: E402
from step1.external.cw_objects import objects                                   # noqa: E402
import cw_objplan_test5 as T                                                    # noqa: E402
import play_cw_grasp as PG                                                      # noqa: E402

SEED0 = 2_009_000                           # + 10,000 x life: the top of the life's play block, met by nothing else


@torch.no_grad()
def imagine_trace(wm, hand, mov, fix, tips, home, plan, H, zs=None):
    """cw_think.imagine's loop, also keeping the block's highest rise (and, given a list zs, its height every step).
    Returns dist (B,), lifted (B,), top (B,)."""
    B = mov.shape[0]; idx = torch.arange(B, device=mov.device)
    m, t = mov.clone(), tips.clone()
    phase = torch.zeros(B, dtype=torch.long, device=mov.device); n_in = torch.zeros_like(phase)
    rest = m[idx, plan.block, 5].clone(); lifted = torch.zeros(B, dtype=torch.bool, device=mov.device)
    top = torch.zeros(B, device=mov.device)
    for _ in range(H):
        blk = m[idx, plan.block]
        tgt, nxt, _, _ = TK.controller(phase, n_in, plan, blk, t, home, rest)
        cmd = tgt - t.reshape(B, 9)
        dt = hand(m, fix, t, cmd).mean(0) if hand is not None else cmd.view(B, 3, 3)
        m = TK.step_objects(m, wm(m, fix, t, cmd).mean(0)); t = t + dt
        if hand is None:
            t = TK.solid(t, m, TK.TIP_R)
        n_in = torch.where(nxt == phase, n_in + 1, torch.zeros_like(n_in)); phase = nxt
        z = m[idx, plan.block, 5]; lifted |= z > rest + TK.LIFTOFF; top = torch.maximum(top, z - rest)
        if zs is not None:
            zs.append((z - rest).cpu().numpy())
    return (m[idx, plan.block, 3:6] - plan.goal).norm(dim=-1), lifted, top


def rank(x):
    r = np.empty(len(x)); r[np.argsort(x, kind="mergesort")] = np.arange(len(x)); return r


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float("nan")


def balanced(pred, real):
    tpr = float(pred[real].mean()) if real.any() else float("nan")
    tnr = float((~pred[~real]).mean()) if (~real).any() else float("nan")
    return float(np.nanmean([tpr, tnr])), tpr, tnr


def summary(g, names, B=2000, seed=0):
    """Per model: balanced accuracy, its parts, Spearman, mean imagined and real rise; CIs over grips; differences."""
    real_l, real_d = np.array([x["real_lift"] for x in g]), np.array([x["real_dist"] for x in g])
    out = dict(n=len(g), real_lift_share=float(real_l.mean()), real_rise_cm=float(np.mean([x["real_top"] for x in g]) * 100))
    rng = np.random.default_rng(seed); boots = [rng.integers(0, len(g), len(g)) for _ in range(B)]
    stat = {}
    for nm in names:
        im_l = np.array([x["im"][nm]["lift"] for x in g]); im_d = np.array([x["im"][nm]["dist"] for x in g])
        ba, tpr, tnr = balanced(im_l, real_l)
        bb = np.array([balanced(im_l[i], real_l[i])[0] for i in boots]); sb = np.array([spearman(im_d[i], real_d[i]) for i in boots])
        stat[nm] = (bb, sb)
        out[nm] = dict(balanced=ba, ci_balanced=[float(np.nanpercentile(bb, 2.5)), float(np.nanpercentile(bb, 97.5))],
                       lift_when_lifted=tpr, no_lift_when_not=tnr, spearman=spearman(im_d, real_d),
                       ci_spearman=[float(np.nanpercentile(sb, 2.5)), float(np.nanpercentile(sb, 97.5))],
                       imagined_lift_share=float(im_l.mean()),
                       imagined_rise_cm=float(np.mean([x["im"][nm]["top"] for x in g]) * 100))
    for nm in names[1:]:
        db, ds = stat[nm][0] - stat[names[0]][0], stat[nm][1] - stat[names[0]][1]
        out[nm]["minus_" + names[0]] = dict(
            balanced=out[nm]["balanced"] - out[names[0]]["balanced"],
            ci_balanced=[float(np.nanpercentile(db, 2.5)), float(np.nanpercentile(db, 97.5))],
            spearman=out[nm]["spearman"] - out[names[0]]["spearman"],
            ci_spearman=[float(np.nanpercentile(ds, 2.5)), float(np.nanpercentile(ds, 97.5))])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", required=True); ap.add_argument("--models", required=True); ap.add_argument("--names", default="")
    ap.add_argument("--life", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="picking,pick_and_place"); ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--reps", type=int, default=2); ap.add_argument("--H", type=int, default=150)
    ap.add_argument("--tag", default="")
    ap.add_argument("--hands", default="", help="the hand each model imagines with (comma list; empty: --hand)")
    ap.add_argument("--trace", type=int, default=0, help="keep the block's rise every step, imagined and real, for "
                    "this many grips a rep (the first)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    from step1.external.cw_client import CWPool
    import cw_pilot as P
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    hand = T.load_hand(a.hand, dev)
    paths = a.models.split(","); names = a.names.split(",") if a.names else [f"m{i}" for i in range(len(paths))]
    models = [T.load_model(p, dev) for p in paths]
    hp = a.hands.split(",") if a.hands else [""] * len(paths)
    assert len(hp) == len(paths), "one hand a model"
    loaded = {p: T.load_hand(p, dev) for p in set(hp) if p}
    hands = [loaded[p] if p else hand for p in hp]
    Tt = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    res = dict(models=dict(zip(names, paths)), hand=a.hand, hands=dict(zip(names, [p or a.hand for p in hp])), life=a.life, H=a.H,
               body={k: v for k, v in sorted(os.environ.items()) if k.startswith("MU_")}, tasks={})
    for task in a.tasks.split(","):
        pool = CWPool(a.n, {"task_generator_id": task}, P.WORLD); lay = pool.describe(); grips = []
        for rep in range(a.reps):
            t0 = time.time()
            rng = np.random.default_rng(9150 + 100 * a.life + zlib.crc32(task.encode()) % 1000 + 10 * rep)
            seeds = [SEED0 + 10_000 * a.life + rep * a.n + i for i in range(a.n)]
            O, _ = PG.worlds_for(pool, lay, task, a.n, seeds, rng); ob = objects(O, lay)
            mind = TK.Thinker(None, hand, TK.Memory(), a.n, device=dev, imagine_on=False); mind.reset(ob)
            drawn = {}
            for w in range(a.n):
                for _ in range(5):
                    g = PG.random_grip(mind, ob, w, rng)
                    if g is not None:
                        drawn[w] = g; break
            valid = sorted(drawn)
            if not valid:
                continue
            P_ = mind._plan([drawn[w][0] for w in valid], [drawn[w][1] for w in valid])
            iv = torch.as_tensor(valid, device=dev)
            im, zim = {}, {}
            for nm, wm, hd in zip(names, models, hands):                    # imagined, as think() imagines
                zim[nm] = []
                d_, l_, top_ = imagine_trace(wm, hd, Tt(ob["movable"])[iv], Tt(ob["fixed"])[iv], Tt(ob["tips"])[iv],
                                             mind.home[iv], P_, a.H, zs=zim[nm] if a.trace else None)
                d0, l0, _ = TK.imagine(wm, hd, Tt(ob["movable"])[iv], Tt(ob["fixed"])[iv], Tt(ob["tips"])[iv],
                                       mind.home[iv], P_, H=a.H)
                assert torch.allclose(d_, d0, atol=1e-5) and bool((l_ == l0).all()), "the trace is not imagine's"
                im[nm] = (d_.cpu().numpy(), l_.cpu().numpy(), top_.cpu().numpy())
            for i, w in enumerate(valid):                                    # then carried out
                mind._adopt(w, P_, i, ob)
            for w in range(a.n):
                if w not in drawn:
                    mind.idle[w] = True
            mind.think = lambda ob_, ws: None; mind._may_rethink = lambda w_: False
            blk = np.array([int(drawn[w][1]["block"]) if w in drawn else 0 for w in range(a.n)])
            rest = ob["movable"][np.arange(a.n), blk, 5].copy(); top = np.zeros(a.n); lift = np.zeros(a.n, bool)
            zreal, phases = [], []
            for _ in range(a.H):
                tg = np.asarray(mind.act(ob), np.float32).reshape(a.n, 9)
                O, _, _, _ = pool.step(tg); ob = objects(O, lay)
                z = ob["movable"][np.arange(a.n), blk, 5]; top = np.maximum(top, z - rest); lift |= z > rest + TK.LIFTOFF
                zreal.append(z - rest); phases.append(mind.phase.cpu().numpy().copy())
            goal = P_.goal.cpu().numpy()
            for i, w in enumerate(valid):
                p = drawn[w][0]
                grips.append(dict(world=int(seeds[w]), depth=float(p["depth"]), rate=float(p["rate"]),
                                  h=float(p["hfrac"][0]), fingers=int((np.asarray(p["face"]) >= 0).sum()),
                                  real_lift=bool(lift[w]), real_top=float(top[w]),
                                  real_dist=float(np.linalg.norm(ob["movable"][w, blk[w], 3:6] - goal[i])),
                                  im={nm: dict(dist=float(im[nm][0][i]), lift=bool(im[nm][1][i]), top=float(im[nm][2][i]))
                                      for nm in names}))
                if i < a.trace:                                              # the rise every 5 steps (cm)
                    grips[-1]["trace"] = dict(real=[round(100 * float(zr[w]), 2) for zr in zreal[::5]],
                                              phase=[int(p_[w]) for p_ in phases[::5]],
                                              **{nm: [round(100 * float(zz[i]), 2) for zz in zim[nm][::5]] for nm in names})
            log(f"{task} rep {rep + 1}/{a.reps}: {len(valid)} grips; the body lifted {lift[valid].mean():.2f}; imagined "
                + ", ".join(f"{nm} {im[nm][1].mean():.2f}" for nm in names) + f" ({time.time() - t0:.0f}s)")
        pool.close()
        s = summary(grips, names)
        res["tasks"][task] = dict(summary=s, grips=grips)
        log(f"{task}: {s['n']} grips, the body lifted {s['real_lift_share']:.2f} (rise {s['real_rise_cm']:.1f} cm)")
        for nm in names:
            q = s[nm]
            log(f"  {nm}: lift foreseen, balanced {q['balanced']:.2f} [{q['ci_balanced'][0]:.2f}, {q['ci_balanced'][1]:.2f}] "
                f"(lifted {q['lift_when_lifted']:.2f}, not {q['no_lift_when_not']:.2f}); final distance ranked, Spearman "
                f"{q['spearman']:.2f} [{q['ci_spearman'][0]:.2f}, {q['ci_spearman'][1]:.2f}]; imagined rise "
                f"{q['imagined_rise_cm']:.1f} cm" + (f"; minus {names[0]}: balanced {q['minus_' + names[0]]['balanced']:+.2f} "
                f"{[round(x, 2) for x in q['minus_' + names[0]]['ci_balanced']]}, Spearman {q['minus_' + names[0]]['spearman']:+.2f} "
                f"{[round(x, 2) for x in q['minus_' + names[0]]['ci_spearman']]}" if nm != names[0] else ""))
        json.dump(res, open(os.path.join(a.out, f"imagine2{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
