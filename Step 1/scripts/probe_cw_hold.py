"""Can MU's body hold a heavy block? (a diagnosis, recorded only; OBS 5.271)

  PYTHONPATH=. /venv/main/bin/python scripts/probe_cw_hold.py --hand <models>/hand.pt --out results/cw5_probe_hold \\
      [--reps 2] [--W 120] [--masses ..] [--depths ..] [--heights ..] [--persist] [--tag _v2]

The mind is left out: no memory, no imagination, no thinking again. Each world is CausalWorld's picking task at its
default (P0) with the block's mass set directly: 20 g (the default), 45 g (space A's heaviest), 70 and 100 g (space B,
P2's heavy blocks). One fixed grip is executed by MU's own body: cw_think's controller with the reflexes the
environment switches on (ADR-E80's body), and its hand model correcting the height, as in every test. The grip is
two fingers on opposite faces, or those and a third on an adjacent face. It squeezes d past the faces (1.0–3.0 cm), at
height h on the faces (0.15, 0.35, 0.55 of the half-height above the middle), and lifts at 5 mm a step. A dropped
block is taken again with the same grip (the body's own reflex).

Per mass, fingers, squeeze and height: how high the block rose, whether it reached its goal's height (within 1 cm),
whether it was there at the end (held), the final fractional success, and the reflexes' events. If some fixed grip
holds the heaviest blocks, MU's failures with them are the mind's choice. If none does, the body needs another way to
hold them. Writes <out>/probe_hold<tag>.json.

The second probe (OBS 5.271's addendum, `--persist --tag _v2`): lighter squeezes, grips lower on the face (down to its
bottom edge), a third finger truly in the grip (on the face beside the pair, pressing as the controller presses a
steadying finger), and no thinking again. In the first probe, frustration's "think again" opened the hand on a held
block, so `--persist` holds on: the body's own capacity, not the mind's decision to let go.
"""
from __future__ import annotations

import argparse, itertools, json, math, os, sys, time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_think as TK                                       # noqa: E402
from step1.external.cw_objects import objects                                   # noqa: E402
import cw_objplan_test5 as T                                                    # noqa: E402

MASSES = (0.02, 0.045, 0.07, 0.10)
DEPTHS = (0.010, 0.015, 0.020, 0.025, 0.030)
HEIGHTS = (0.15, 0.35, 0.55)
FINGERS = (2, 3)
RATE = 0.005


def grip_plan(mind, ob, w, depth, h, fingers, rate=RATE):
    """The plan for world w, mapped as MU maps a recalled grip (cw_think.Thinker.think), with nothing varied. With
    three fingers, the third (left out by the mapping, which keeps a grip's opposite pair) is put on the free face
    nearest its own side."""
    mov, fix, gl, tips = ob["movable"], ob["fixed"], ob["goal"], ob["tips"]
    s = TK.subgoals(mov[w], gl[w], fix[w])[0]; b = mov[w, s["block"]]
    face = np.array([0, 2, 1 if fingers == 3 else -1]); touching = face >= 0
    ep = TK.Episode(face=face, lat=np.zeros(3), hfrac=np.full(3, h), touching=touching, depth=depth, rate=rate,
                    size=b[0:3].copy(), rise=0.10, held=60)
    others = np.concatenate([fix[w][:, :10], np.delete(mov[w], s["block"], 0)[:, :10]], 0)
    mapped, cost = TK.map_grip(ep, b, mind.home_np[w], others, walls=others)
    if fingers == 3 and (mapped < 0).any():
        i3 = int(np.flatnonzero(mapped < 0)[0]); free = [f for f in range(4) if f not in mapped]
        q_ = b[6:10] / max(np.linalg.norm(b[6:10]), 1e-8)
        yw = math.atan2(2 * (q_[3] * q_[2] + q_[0] * q_[1]), 1 - 2 * (q_[1] ** 2 + q_[2] ** 2))
        bearing = math.atan2(mind.home_np[w, i3, 1] - b[4], mind.home_np[w, i3, 0] - b[3])
        mapped = mapped.copy(); mapped[i3] = min(free, key=lambda f: abs(math.remainder(yw + f * math.pi / 2 - bearing, 2 * math.pi)))
    q = b[6:10] / max(np.linalg.norm(b[6:10]), 1e-8)
    yaw = math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))
    direct = all(TK._reachable(tips[w, i], [b[3] + math.cos(yaw + f * math.pi / 2) * (b[0 + f % 2] / 2 + TK.TIP_R + TK.CLEAR),
                                            b[4] + math.sin(yaw + f * math.pi / 2) * (b[0 + f % 2] / 2 + TK.TIP_R + TK.CLEAR), b[5]], others)
                 for i, f in enumerate(mapped) if f >= 0)
    p = dict(face=mapped, lat=np.zeros(3), hfrac=np.full(3, h), depth=depth, rate=rate, use=mapped >= 0,
             safe_z=-1.0 if direct else s["safe_z"])
    return p, s, float(cost)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="", help="with --trace: also the world model's predicted rise of the block "
                    "each step (its members' mean and spread), to see whether a heavy block surprises it (OBS 5.280)")
    ap.add_argument("--reps", type=int, default=2); ap.add_argument("--W", type=int, default=120)
    ap.add_argument("--masses", default=",".join(map(str, MASSES))); ap.add_argument("--depths", default=",".join(map(str, DEPTHS)))
    ap.add_argument("--heights", default=",".join(map(str, HEIGHTS))); ap.add_argument("--fingers", default="2,3")
    ap.add_argument("--persist", action="store_true", help="never think again: hold on (the body's own capacity)")
    ap.add_argument("--rates", default=str(RATE), help="lift rates (m a step; the lift's lead is twice the rate)")
    ap.add_argument("--trace", action="store_true", help="every step: the phase, the block's height, and the gripping "
                    "fingertips' commanded and reached height (can the weight be felt? OBS 5.278)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    fl = lambda x: tuple(float(v) for v in x.split(","))
    masses, depths, heights, fingers_ = fl(a.masses), fl(a.depths), fl(a.heights), tuple(int(v) for v in a.fingers.split(","))
    torch.set_num_threads(2)
    from step1.external.cw_client import CWPool
    import cw_pilot as P
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    hand = T.load_hand(a.hand, dev)
    wm = T.load_model(a.model, dev) if a.model else None
    rates = fl(a.rates)
    combos = [c for c in itertools.product(masses, fingers_, depths, heights, rates) for _ in range(a.reps)]
    pool = CWPool(a.W, {"task_generator_id": "picking"}, P.WORLD); lay = pool.describe()
    name = lay.names("movable")[0]
    rows = []
    for k in range(0, len(combos), a.W):
        batch = combos[k:k + a.W]; n = len(batch); t0 = time.time()
        seeds = [10_000 * 0 + j for j in range(a.W)]                   # P0's own development worlds (all alike)
        O = T.start(pool, lay, "picking", ["P0"] * a.W, seeds)
        wmass = [c[0] for c in batch] + [MASSES[0]] * (a.W - n)       # each world's mass
        ok, O = pool.physics_subset(list(range(a.W)), [{name: {"mass": float(m)}} for m in wmass])
        ob = objects(O, lay)
        mind = TK.Thinker(None, hand, TK.Memory(), a.W, device=dev, imagine_on=False)
        mind.reset(ob); mind.think = lambda ob_, worlds: None              # no thinking: the body alone
        if a.persist:
            mind._may_rethink = lambda w_: False                           # and no letting go to think again
        plans = []
        for w in range(a.W):
            m, f, d, h, r = batch[w] if w < n else batch[0]
            p, s, cost = grip_plan(mind, ob, w, d, h, f, r)
            mind._adopt(w, mind._plan([p], [s]), 0, ob); plans.append((p, s, cost))
        rest = ob["movable"][:, 0, 5].copy(); goal_z = np.array([pl[1]["goal"][2] for pl in plans])
        top = np.zeros(a.W); reached = np.zeros(a.W, bool); fs = np.zeros(a.W)
        tr = [[] for _ in range(a.W)]
        for t in range(250):
            ph0 = mind.phase.cpu().numpy().copy(); tg = mind.act(ob).reshape(a.W, 3, 3)
            if a.trace and wm is not None:
                with torch.no_grad():
                    Tt = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
                    tips_ = Tt(ob["tips"]).reshape(a.W, 9)
                    dpred = wm(Tt(ob["movable"]), Tt(ob["fixed"]), tips_.view(a.W, 3, 3), Tt(tg.reshape(a.W, 9)) - tips_)[..., 0, 2]
                    pmean, psd = dpred.mean(0).cpu().numpy(), dpred.std(0).cpu().numpy()
            O, _, _, I = pool.step(tg.reshape(a.W, 9)); ob2 = objects(O, lay)
            if a.trace:
                use = mind.plan.use.cpu().numpy()
                for w in range(a.W):
                    u = use[w]
                    tr[w].append((int(ph0[w]), round(float(ob["movable"][w, 0, 5]), 5),
                                  round(float(tg[w, u, 2].mean()), 5), round(float(np.asarray(ob["tips"])[w, u, 2].mean()), 5),
                                  round(float(np.asarray(ob2["tips"])[w, u, 2].mean()), 5))
                                 + ((round(float(pmean[w]), 6), round(float(psd[w]), 6)) if wm is not None else ()))
            ob = ob2
            z = ob["movable"][:, 0, 5]; top = np.maximum(top, z - rest)
            reached |= np.abs(z - goal_z) < 0.01
            fs = np.array([i_.get("fractional_success", 0.0) for i_ in I], float)
        z = ob["movable"][:, 0, 5]
        for w in range(n):
            m, f, d, h, r = batch[w]
            rows.append(dict(mass=m, fingers=f, depth=d, h=h, rate=r, ok=bool(ok[w]), map_cost=plans[w][2],
                             face=[int(x) for x in plans[w][0]["face"]],
                             rise_cm=round(100 * float(top[w]), 2), reached=bool(reached[w]),
                             held=bool(abs(z[w] - goal_z[w]) < 0.01), end_below_goal_cm=round(100 * float(goal_z[w] - z[w]), 2),
                             fs=float(fs[w]), attempts=int(mind.attempts[w]), events=dict(Counter(mind.events[w])),
                             **({"trace": tr[w]} if a.trace else {})))
        log(f"batch {k // a.W + 1}: {n} grips, {round(time.time() - t0)}s; held {np.mean([r['held'] for r in rows[-n:]]):.2f}")
        json.dump(dict(rows=rows, masses=masses, depths=depths, heights=heights, rates=rates, persist=a.persist,
                       body={k_: os.environ.get(k_) for k_ in sorted(os.environ) if k_.startswith("MU_")}),
                  open(os.path.join(a.out, f"probe_hold{a.tag}.json"), "w"), indent=1)
    pool.close()
    print("\nheld at the goal at the end (share of grips), by mass and squeeze; best height in brackets")
    for m in masses:
        for f in fingers_:
            cells = []
            for d in depths:
                rs = [r for r in rows if r["mass"] == m and r["fingers"] == f and r["depth"] == d]
                byh = {h: np.mean([r["held"] for r in rs if r["h"] == h]) for h in heights}
                hb = max(byh, key=byh.get)
                cells.append(f"{100 * d:.1f}cm {np.mean([r['held'] for r in rs]):.2f} ({hb}: {byh[hb]:.2f})")
            print(f"  {1000 * m:4.0f} g, {f} fingers: " + " | ".join(cells))


if __name__ == "__main__":
    main()
