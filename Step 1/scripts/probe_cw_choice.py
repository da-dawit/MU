"""Does MU's imagination choose the better grip? (OBS 5.281; a diagnosis, recorded only.)

  PYTHONPATH=. /venv/main/bin/python scripts/probe_cw_choice.py --life_dir results/cw5_practice_v2/lives/P_s0 \\
      --life 0 --hand <models>/hand.pt --models <a>.pt,<b>.pt --hands <ha>.pt,<hb>.pt --names oo,gg \\
      --out results/cw5_grasp/probe [--tasks picking,pick_and_place,stacking2,pushing] [--groups 4] [--k 16] \\
      [--batches 12] [--H 150] [--tag _s0]

What decides MU's grip is its imagination: in the tests every picking decision was imagined (the gut alone chose
none). Here each world is made k times over (the same seed, the same physics drawn), and the life's own mind (its gut
mind from life_dir, frozen, with the felt memory it lived with) builds its candidates for it as Thinker.think does:
the recalled grips mapped and varied. Each candidate is then carried out in its own copy of the world by MU's body
(the life's hand, the environment's reflexes, the memory's starting squeeze; no thinking again) for the task's own
episode, and its last fractional success read. Each model (a world model with the hand it imagines with) scores
every candidate as think() does (cw_think.imagine for H steps, then imagined_score with the gut's valence and the
effort term), and its choice is the lowest score. Per model, over worlds:
- its choice's real success, against the mean over the candidates (a choice at random) and the best of them;
- how well its scores rank the candidates within a world (Spearman, averaged);
- the paired difference of its choice's success from the first model's, bootstrap CI over worlds.
Also "blind": the choice of an imagination that foresees nothing (every distance alike, nothing lifted), so effort
and the gut alone decide. Worlds: seeds 2,009,500 + 10,000 x life + batch x groups + group, P10 and P10d with space
A's physics drawn anew (play's worlds, met by nothing else; --seed0 moves them). With --scene, each world also keeps
its scene (the block, its goal, the fixed objects, the fingers' homes) and each candidate its whole grip (faces,
places, heights, fingers used, its subgoal) and what it did to its block (felt_of: steady, twisted, slid, fell, the
reflexes' events), for learning which arrangements work (ADR-E87, OBS 5.288). Writes <out>/choice<tag>.json.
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

SEED0 = 2_009_500


def jl(x):
    return np.round(np.asarray(x, float), 5).tolist()


def felt_of(z, q, tz, use, rest, events, window=40):
    """What a try did to its block, in the body's terms, no task and no score (OBS 5.288): it left its rest by 5 mm; in
    the next `window` steps it twisted past 20 degrees, slid 1 cm in the grip, or fell back to its rest; steady if it
    left and did none of these; and the reflexes' events over the try."""
    up = z > rest + 0.005; out = dict(left=bool(up.any()), twisted=False, slid=False, fell=False, steady=False,
                                      top=float(z.max() - rest), slips=events.count("slip"), sinks=events.count("sink"),
                                      tilts=events.count("tilt"), drops=events.count("drop"))
    if not up.any():
        return out
    t0 = int(up.argmax()); w = slice(t0, t0 + window)
    qq = q[w]; x, y, zq, wq = qq[:, 0], qq[:, 1], qq[:, 2], qq[:, 3]
    v = np.stack([np.abs(2 * (x * zq - wq * y)), np.abs(2 * (y * zq + wq * x)), np.abs(1 - 2 * (x * x + y * y))], -1).max(-1)
    rel = z[w] - tz[w][:, use].mean(1)
    out.update(twisted=bool(np.degrees(np.arccos(np.clip(v, -1, 1))).max() > 20), slid=bool(rel[0] - rel.min() > 0.01),
               fell=bool(z[w][5:].min(initial=np.inf) < rest + 0.002))
    out["steady"] = not (out["twisted"] or out["slid"] or out["fell"])
    return out


def rank(x):
    r = np.empty(len(x)); r[np.argsort(x, kind="mergesort")] = np.arange(len(x)); return r


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float("nan")


def boot(x, B=4000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--life_dir", required=True); ap.add_argument("--life", type=int, required=True)
    ap.add_argument("--hand", required=True, help="the body's hand (the life's own)")
    ap.add_argument("--models", default="", help="the world models scored (empty: none, the tries only: deliberate "
                    "practice, ADR-E87; the mind then sees with --see_model and imagines nothing)")
    ap.add_argument("--see_model", default="", help="the life's world model, to see the scene with when no model is scored")
    ap.add_argument("--hands", default=""); ap.add_argument("--names", default="")
    ap.add_argument("--out", required=True); ap.add_argument("--tasks", default="picking,pick_and_place,stacking2,pushing")
    ap.add_argument("--groups", type=int, default=4); ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--batches", type=int, default=12); ap.add_argument("--H", type=int, default=150)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed0", type=int, default=SEED0, help="the first world's seed (+ 10,000 x life)")
    ap.add_argument("--scene", action="store_true", help="keep each world's scene and each candidate's whole grip")
    ap.add_argument("--protocol", default="", help="a benchmark protocol's own worlds (e.g. P0) instead of play's "
                    "P10/P10d with space A's physics drawn anew: a diagnosis of a test protocol (OBS 5.286)")
    a = ap.parse_args()
    torch.set_num_threads(2)
    from step1.external.cw_client import CWPool
    import cw_pilot as P
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    body_hand = T.load_hand(a.hand, dev)
    paths = [p for p in a.models.split(",") if p]; names = a.names.split(",") if a.names else [f"m{i}" for i in range(len(paths))]
    hp = a.hands.split(",") if a.hands else [""] * len(paths); assert len(hp) == len(paths)
    models = [T.load_model(p, dev) for p in paths]
    see = models[0] if models else (T.load_model(a.see_model, dev) if a.see_model else None)
    hl = {p: T.load_hand(p, dev) for p in set(hp) if p}; hands = [hl[p] if p else body_hand for p in hp]
    mem = pickle.load(open(os.path.join(a.life_dir, "felt_memory.pkl"), "rb"))
    n = a.groups * a.k
    Tt = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    res = dict(life_dir=a.life_dir, models=dict(zip(names, paths)), hands=dict(zip(names, [p or a.hand for p in hp])),
               H=a.H, k=a.k, body={k_: v for k_, v in sorted(os.environ.items()) if k_.startswith("MU_")}, tasks={})
    log(f"memory: {len(mem)} felt tries from {a.life_dir}; {a.groups} worlds x {a.k} copies a batch")
    for task in a.tasks.split(","):
        pool = CWPool(n, {"task_generator_id": task}, P.WORLD); lay = pool.describe(); ep_len = EPISODE.get(task, 250)
        rng = np.random.default_rng(9550 + 100 * a.life + zlib.crc32(task.encode()) % 1000); worlds = []
        for b in range(a.batches):
            t0 = time.time()
            gseeds = [a.seed0 + 10_000 * a.life + b * a.groups + g for g in range(a.groups)]
            seeds = [gseeds[i // a.k] for i in range(n)]
            names_w = ([a.protocol] * n if a.protocol else ["P10d" if (i // a.k) % 2 else "P10" for i in range(n)])
            O = T.start(pool, lay, task, names_w, seeds)
            if not a.protocol:                                           # play's worlds: physics drawn anew
                draws = CL.physics_draws(lay, a.groups, rng, ["A"] * a.groups)
                ok, O2 = pool.intervene_subset(list(range(n)), [draws[i // a.k] for i in range(n)])
                O = np.where(np.asarray(ok, bool)[:, None], O2, O) if O2 is not None else O
            ob = objects(O, lay); ob0 = {k_: np.array(v_) for k_, v_ in ob.items()}
            # the life's mind builds its candidates for each world's first copy (think(), its _taught hook)
            mind, _ = gut_mind(a.life_dir, see, hands[0] if hands else body_hand, mem, n, device=dev, task=task, H=a.H,
                               imagine_on=bool(models))
            mind.rng = np.random.default_rng(b); mind.reset(ob)
            cap = {}
            mind._taught = lambda ws, rows, score, imagined: cap.update(ws=np.asarray(ws), rows=rows, score=np.asarray(score))
            firsts = [g * a.k for g in range(a.groups)]
            mind.think(ob, firsts)
            if not cap:
                log(f"{task} batch {b + 1}: no candidates"); continue
            ws, rows = cap["ws"], cap["rows"]
            take = {g: [i for i in np.flatnonzero(ws == g * a.k)][:a.k] for g in range(a.groups)}
            sel = [i for g in range(a.groups) for i in take[g]]
            Pl = mind._plan([rows[i][2] for i in sel], [rows[i][1] for i in sel])
            wsel = torch.as_tensor(ws[sel], device=dev)
            gut = Tt([rows[i][2]["valence"] for i in sel])
            scores, imag = {}, {}
            for nm, wm, hd in zip(names, models, hands):                     # each model imagines every candidate
                with torch.no_grad():
                    d_, l_, _ = TK.imagine(wm, hd, Tt(ob["movable"])[wsel], Tt(ob["fixed"])[wsel], Tt(ob["tips"])[wsel],
                                           mind.home[wsel], Pl, H=a.H)
                    sc = TK.imagined_score(d_, l_, gut, Pl.depth)
                scores[nm] = sc.cpu().numpy(); imag[nm] = (d_.cpu().numpy(), l_.cpu().numpy())
            blind = TK.imagined_score(torch.full_like(gut, 0.1), torch.zeros_like(gut, dtype=torch.bool), gut, Pl.depth).cpu().numpy()
            # every candidate carried out in its own copy of its world by the body, for the task's episode
            body = TK.Thinker(None, body_hand, mem, n, device=dev, imagine_on=False, rng=np.random.default_rng(0))
            body.reset(ob); body.think = lambda ob_, ws_: None; body._may_rethink = lambda w_: False
            slot = []
            for g in range(a.groups):
                for j, i in enumerate(take[g]):
                    slot.append(g * a.k + j)
            Pb = body._plan([rows[i][2] for i in sel], [rows[i][1] for i in sel])
            for c, s_ in enumerate(slot):
                body._adopt(s_, Pb, c, ob)
            for s_ in set(range(n)) - set(slot):
                body.idle[s_] = True
            fs = np.zeros(n); fsH = np.zeros(n)
            kept = dict(z=[], q=[], tz=[])                               # (--scene) each step, for what each try did
            for t in range(ep_len):
                O, _, _, I = pool.step(np.asarray(body.act(ob), np.float32).reshape(n, 9)); ob = objects(O, lay)
                fs = np.array([i_.get("fractional_success", 0.0) for i_ in I], float)
                if t == a.H - 1:
                    fsH = fs.copy()
                if a.scene:
                    kept["z"].append(ob["movable"][..., 5].copy()); kept["q"].append(ob["movable"][..., 6:10].copy())
                    kept["tz"].append(np.asarray(ob["tips"])[..., 2].copy())
            c = 0
            for g in range(a.groups):
                m = len(take[g])
                if m < 2:
                    c += m; continue
                idx = list(range(c, c + m)); real = fs[[slot[i] for i in idx]]
                w = dict(seed=gseeds[g], world=names_w[g * a.k], n=m, real=real.round(4).tolist(),
                         real_H=fsH[[slot[i] for i in idx]].round(4).tolist(),
                         depth=[round(float(rows[sel[i]][2]["depth"]), 4) for i in idx],
                         rate=[round(float(rows[sel[i]][2]["rate"]), 4) for i in idx],
                         h=[round(float(rows[sel[i]][2]["hfrac"][0]), 3) for i in idx],
                         valence=[round(float(rows[sel[i]][2]["valence"]), 3) for i in idx],
                         blind=blind[idx].round(5).tolist(),
                         scores={nm: scores[nm][idx].round(5).tolist() for nm in names},
                         dist={nm: imag[nm][0][idx].round(4).tolist() for nm in names},
                         lifted={nm: imag[nm][1][idx].astype(int).tolist() for nm in names})
                if a.scene:                                                  # (ADR-E87) what each grip was, where
                    w["felt"] = [felt_of(np.array(kept["z"])[:, slot[i], int(rows[sel[i]][1]["block"])],
                                         np.array(kept["q"])[:, slot[i], int(rows[sel[i]][1]["block"])],
                                         np.array(kept["tz"])[:, slot[i]], np.asarray(rows[sel[i]][2]["use"], bool),
                                         float(ob0["movable"][slot[i], int(rows[sel[i]][1]["block"]), 5]),
                                         body.events[slot[i]]) for i in idx]
                    w0 = g * a.k; sg0 = rows[sel[idx[0]]][1]
                    w["scene"] = dict(block=int(sg0["block"]), movable=jl(ob0["movable"][w0]), goal=jl(ob0["goal"][w0]),
                                      fixed=jl(ob0["fixed"][w0]), home=jl(mind.home_np[w0]), tips=jl(ob0["tips"][w0]))
                    w["grips"] = [dict(face=[int(x) for x in rows[sel[i]][2]["face"]], lat=jl(rows[sel[i]][2]["lat"]),
                                       hfrac=jl(rows[sel[i]][2]["hfrac"]), use=[bool(x) for x in rows[sel[i]][2]["use"]],
                                       safe_z=float(rows[sel[i]][2]["safe_z"]), source=str(rows[sel[i]][2].get("source", "")),
                                       subgoal=dict(block=int(rows[sel[i]][1]["block"]), goal=jl(rows[sel[i]][1]["goal"]),
                                                    release=bool(rows[sel[i]][1]["release"]),
                                                    carry_z=float(rows[sel[i]][1]["carry_z"]),
                                                    yaw=float(rows[sel[i]][1].get("yaw", 0.0)),
                                                    sym=float(rows[sel[i]][1].get("sym", np.pi / 2))))
                                  for i in idx]
                worlds.append(w); c += m
            log(f"{task} batch {b + 1}/{a.batches}: {len(sel)} candidates in {a.groups} worlds, mean real "
                f"{fs[slot].mean():.3f} ({time.time() - t0:.0f}s)")
        pool.close()
        out = dict(worlds=len(worlds))
        mean_ = np.array([np.mean(w["real"]) for w in worlds]); best_ = np.array([np.max(w["real"]) for w in worlds])
        out["random"] = boot(mean_); out["best"] = boot(best_)
        pick = lambda key: np.array([w["real"][int(np.argmin(key(w)))] for w in worlds])
        chosen = {nm: pick(lambda w, nm=nm: w["scores"][nm]) for nm in names}
        chosen["blind"] = pick(lambda w: w["blind"])
        for nm, x in chosen.items():
            sp = [spearman(-np.asarray(w["scores"][nm] if nm != "blind" else w["blind"]), np.asarray(w["real"])) for w in worlds]
            out[nm] = dict(choice=boot(x), gain=boot(x - mean_), regret=boot(best_ - x),
                           spearman=float(np.nanmean(sp)), spearman_ci=list(boot([s for s in sp if np.isfinite(s)])[1:]))
            if names and nm != names[0]:
                out[nm]["minus_" + names[0]] = boot(x - chosen[names[0]])
        res["tasks"][task] = dict(summary=out, worlds=worlds)
        log(f"{task}: {len(worlds)} worlds; random choice {out['random'][0]:.3f}, best of the candidates {out['best'][0]:.3f}")
        for nm in list(names) + ["blind"]:
            q = out[nm]
            log(f"  {nm:6s}: its choice {q['choice'][0]:.3f} [{q['choice'][1]:.3f}, {q['choice'][2]:.3f}], gain over random "
                f"{q['gain'][0]:+.3f} [{q['gain'][1]:+.3f}, {q['gain'][2]:+.3f}], within-world Spearman {q['spearman']:+.2f}"
                + (f"; minus {names[0]} {q['minus_' + names[0]][0]:+.3f} [{q['minus_' + names[0]][1]:+.3f}, "
                   f"{q['minus_' + names[0]][2]:+.3f}]" if names and nm != names[0] else ""))
        json.dump(res, open(os.path.join(a.out, f"choice{a.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
