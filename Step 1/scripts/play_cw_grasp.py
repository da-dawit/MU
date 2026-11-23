"""Grasping play: MU's body takes, lifts, carries and sets down blocks in its training space, every step recorded for
the world model (OBS 5.281). MU is Dawit Chun's idea.

  PYTHONPATH=. /venv/main/bin/python scripts/play_cw_grasp.py --hand <models>/hand.pt --out results/cw5_grasp/G_s0 \\
      --life 0 [--tasks pushing,picking,stacking2,pick_and_place] [--episodes 20] [--n 64] [--ep 250]

Why (OBS 5.280): the world models learned from play's babble (collect_objects5), whose grasp reflex closes all three
fingertips about a block's middle and rises a little, and they imagine a block held by MU's own grips falling: four
lives of five never imagine a lift. A child learns what holding is by holding things. Here MU's own body (cw_think's
controller with the reflexes the environment switches on, and its hand model) carries out grips that nothing chose:
whenever a world has no grip (at the start, or when a subgoal was met), its next subgoal gets one drawn at random over
what the mind itself can choose (Thinker.think's ranges): the opposite pair a recalled grip keeps, and in three of ten
a third finger on the face beside it; the place across the faces; the height on them (0.15-0.6 of the half-height);
the squeeze (0.3-3 cm past the faces) and the lift's pace (1-10 mm a step), both log-uniform. There is no memory,
imagination or letting go to think again: a dropped block is taken again with the same grip (the body's reflex).
Nothing in it is task-specific: subgoals come from the goals, as in every life and test.

Worlds: as play's, P10 (everything in space A) with every movable object's mass and the frictions drawn anew within
space A; half of them P10d (P10 with the robot's own default fingers, as in ten of the twelve test protocols). Seeds
2,005,000 + 10,000 x life + episode x n + world: the upper half of the life's own play block (its babble used
2,000,000 + 10,000 x life up to + 2,560), never a test's (development < 120,000, lockbox 9,000,000+), a life's
(7,000,000+) or practice's (8,000,000+). Writes <out>/<task>.npz in play's format (mov, fix, tips, cmd, mov2, tips2:
one row a step and world, and the objects' names), which train_objworld5.py --data <play>,<this> reads beside the
life's own play. Per episode it logs how many worlds lifted their block 3 cm or more, and how many dropped it.
"""
from __future__ import annotations

import argparse, math, os, sys, time, zlib

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_think as TK                                       # noqa: E402
from step1.external.cw_objects import objects                                   # noqa: E402
import collect_objects5 as CL                                                   # noqa: E402
import cw_objplan_test5 as T                                                    # noqa: E402

WORLD_SEED0 = 2_005_000                     # + 10,000 x life: the upper half of the life's play block


def yaw_of(b):
    q = b[6:10] / max(np.linalg.norm(b[6:10]), 1e-8)
    return math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))


def random_grip(mind, ob, w, rng):
    """A grip drawn at random for world w's next subgoal, mapped onto its block as Thinker.think maps a recalled one
    (map_grip, and reaching over only what is in the way). Returns (plan dict, subgoal), or None."""
    mov, fix, gl, tips = ob["movable"], ob["fixed"], ob["goal"], ob["tips"]
    sg = TK.subgoals(mov[w], gl[w], fix[w])
    if not sg:
        return None
    s = sg[0]; b = mov[w, s["block"]]
    third = rng.random() < 0.3
    face = np.array([0, 2, 1 if third else -1]); touching = face >= 0
    h = float(rng.uniform(0.15, 0.6))
    depth = float(np.exp(rng.uniform(math.log(0.003), math.log(0.03))))
    rate = float(np.exp(rng.uniform(math.log(0.001), math.log(0.01))))
    lat = np.clip(rng.normal(0, 0.12, 3), -0.3, 0.3)
    ep = TK.Episode(face=face, lat=lat, hfrac=np.full(3, h), touching=touching, depth=depth, rate=rate,
                    size=b[0:3].copy(), rise=0.10, held=60)
    others = np.concatenate([fix[w][:, :10], np.delete(mov[w], s["block"], 0)[:, :10]], 0)
    mapped, cost = TK.map_grip(ep, b, mind.home_np[w], others, walls=others)
    if not np.isfinite(cost):
        return None
    yw = yaw_of(b)
    if third and (mapped < 0).any():                       # the third finger on the free face nearest its own side
        i3 = int(np.flatnonzero(mapped < 0)[0]); free = [f for f in range(4) if f not in mapped]
        bearing = math.atan2(mind.home_np[w, i3, 1] - b[4], mind.home_np[w, i3, 0] - b[3])
        mapped = mapped.copy(); mapped[i3] = min(free, key=lambda f: abs(math.remainder(yw + f * math.pi / 2 - bearing, 2 * math.pi)))
    direct = all(TK._reachable(tips[w, i], [b[3] + math.cos(yw + f * math.pi / 2) * (b[0 + f % 2] / 2 + TK.TIP_R + TK.CLEAR),
                                            b[4] + math.sin(yw + f * math.pi / 2) * (b[0 + f % 2] / 2 + TK.TIP_R + TK.CLEAR), b[5]], others)
                 for i, f in enumerate(mapped) if f >= 0)
    return dict(face=mapped, lat=lat, hfrac=np.full(3, h), depth=depth, rate=rate, use=mapped >= 0,
                safe_z=-1.0 if direct else s["safe_z"]), s


def player(mind, rng):
    """The play's think: a random grip for every world that needs one (act() asks at the start and when a subgoal
    was met); a world with no subgoal left, or none that maps, goes idle."""
    def think(ob, worlds):
        rows = []
        for w in worlds:
            g = None
            for _ in range(5):
                g = random_grip(mind, ob, w, rng)
                if g is not None:
                    break
            if g is None:
                mind.idle[w] = True
            else:
                rows.append((w, g))
        if rows:
            P_ = mind._plan([g[0] for _, g in rows], [g[1] for _, g in rows])
            for i, (w, _) in enumerate(rows):
                mind._adopt(w, P_, i, ob)
    return think


def worlds_for(pool, lay, task, n, seeds, rng):
    """Play's worlds (collect_objects5.collect): the protocol world, then its physics drawn anew within space A."""
    names = ["P10d" if i % 2 else "P10" for i in range(n)]
    O = T.start(pool, lay, task, names, seeds)
    ok, O2 = pool.intervene_subset(list(range(n)), CL.physics_draws(lay, n, rng, ["A"] * n))
    O = np.where(np.asarray(ok, bool)[:, None], O2, O) if O2 is not None else O
    return O, int((~np.asarray(ok, bool)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--life", type=int, required=True, help="the life: its seeds (worlds and grips) are its own")
    ap.add_argument("--tasks", default="pushing,picking,stacking2,pick_and_place")
    ap.add_argument("--episodes", type=int, default=20); ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--ep", type=int, default=250)
    a = ap.parse_args()
    assert a.episodes * a.n <= 5000, "the life's half block holds 5,000 worlds"
    torch.set_num_threads(2)
    from step1.external.cw_client import CWPool
    import cw_pilot as P
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    hand = T.load_hand(a.hand, dev)
    log(f"grasping play, life {a.life}; body: " + " ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("MU_")))
    for task in a.tasks.split(","):
        rng = np.random.default_rng(7150 + 100 * a.life + zlib.crc32(task.encode()) % 1000)
        pool = CWPool(a.n, {"task_generator_id": task}, P.WORLD); lay = pool.describe()
        rec = {k: [] for k in ("mov", "fix", "tips", "cmd", "mov2", "tips2")}
        lifted, dropped, refused, t0 = [], [], 0, time.time()
        for e in range(a.episodes):
            seeds = [WORLD_SEED0 + 10_000 * a.life + e * a.n + i for i in range(a.n)]
            O, r = worlds_for(pool, lay, task, a.n, seeds, rng); refused += r; ob = objects(O, lay)
            mind = TK.Thinker(None, hand, TK.Memory(), a.n, device=dev, imagine_on=False); mind.reset(ob)
            mind.think = player(mind, rng); mind._may_rethink = lambda w_: False
            rest = ob["movable"][..., 5].copy(); top = np.zeros_like(rest)
            for t in range(a.ep):
                tg = np.asarray(mind.act(ob), np.float32).reshape(a.n, 9)
                O2, _, _, _ = pool.step(tg); ob2 = objects(O2, lay)
                rec["mov"].append(ob["movable"]); rec["fix"].append(ob["fixed"]); rec["tips"].append(ob["tips"])
                rec["cmd"].append(tg - np.asarray(ob["tips"]).reshape(a.n, 9))
                rec["mov2"].append(ob2["movable"]); rec["tips2"].append(ob2["tips"])
                top = np.maximum(top, ob2["movable"][..., 5] - rest); ob = ob2
            up = (top > 0.03).any(-1); low = ((ob["movable"][..., 5] - rest) < 0.01) & (top > 0.03)
            lifted.append(float(up.mean())); dropped.append(float(low.any(-1).mean()))
            log(f"{task} episode {e + 1}/{a.episodes}: lifted 3 cm or more in {lifted[-1]:.2f} of worlds, back down "
                f"(set down or dropped) in {dropped[-1]:.2f} ({time.time() - t0:.0f}s)")
        pool.close()
        out = {k: np.concatenate(v).astype(np.float32) for k, v in rec.items()}
        np.savez_compressed(os.path.join(a.out, f"{task}.npz"), **out, refused=np.array(refused),
                            movable=np.array(lay.names("movable")), fixed=np.array(lay.names("fixed")),
                            goals=np.array(lay.names("goal")))
        moved = float(np.abs(out["mov2"][..., 3:6] - out["mov"][..., 3:6]).sum(-1).mean() * 1000)
        rose = float((out["mov2"][..., 5] - out["mov"][..., 5] > 0.001).mean())
        log(f"{task}: {len(out['mov'])} transitions in {time.time() - t0:.0f}s; objects moved {moved:.2f} mm a step on "
            f"average, rose more than 1 mm in {rose:.1%} of steps; lifted 3 cm or more in {np.mean(lifted):.2f} of "
            f"worlds; physics refused {refused}")


if __name__ == "__main__":
    main()
