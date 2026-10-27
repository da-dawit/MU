"""Play for the object-centric world model (ADR-E54, items 1-2): any CausalWorld task, its objects from its own keys.

  PYTHONPATH=. /venv/main/bin/python scripts/collect_objects5.py --tasks pushing,picking,stacking2,pick_and_place \\
      --out results/cw_objects5 [--n 64] [--episodes 20] [--ep 250] [--seed 5150] [--world_seed0 2000000]

Each episode starts from a P10 world (every variable drawn in space A), and its physics is drawn anew within space A
(every movable object's mass 15-45 g, floor and stage friction 0.3-0.6), so the model meets light and heavy, sticky
and slippery objects within what the published agents trained on. Space B (45-100 g, 0.6-0.8) is the benchmark's
held-out space: until 2026-10-27 half of play started from P11 (space B) and the tasks without protocols drew B's
physics half the time, so the tests' held-out values were seen in play (plays 1-2 and the hard play behind MU-3 v7's
felt memory, objworld7 and hand7). They are seen only when asked for now (--worlds P10,P11; --spaces A,B).

A task without protocols (towers, general, creative_stacked_blocks) starts from its default structure with the robot
at its rest pose, as the benchmark tasks do (their generators start it raised, where the fingertips' inverse kinematics
is singular and play never reached a block), and its physics is set directly (OBS 5.151). Each life plays its own
worlds: --seed seeds the hand's babble and the physics drawn, --world_seed0 the protocol worlds (2,000,000 + 10,000 x
life for the grown MU, 2,500,000 + 10,000 x life for the child: run_queue_cw5_gut.sh). The hand babbles around one
movable object chosen per episode (ObjectBabble): it gathers the fingertips about it, wanders smoothly, and now and
then a grasp reflex closes on it and rises, so held, lifted and slipping objects are all in the record.
Writes <out>/<task>.npz: mov, fix, tips, cmd, mov2, tips2 (one row per step and world) and the objects' names.
"""
from __future__ import annotations

import argparse, os, sys, time, zlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_objects import objects                                   # noqa: E402

SPACE = {"A": ((0.015, 0.045), (0.3, 0.6)), "B": ((0.045, 0.1), (0.6, 0.8))}   # CausalWorld's mass, friction ranges
WORLD_SPACE = {"P10": "A", "P11": "B"}                     # a protocol's world allows only its own space's values
WORLDS, SPACES = "P10", "A"                                # play's worlds and physics: space A only (the docstring)
WORLD_SEED0 = 2_000_000                                    # play's protocol worlds: 2,000,000-2,999,999
BENCH = {"pushing", "picking", "pick_and_place", "stacking2"}   # tasks with CausalWorld's benchmark protocols
LOW = np.array([-0.5, -0.5, 0.0] * 3, np.float32); HIGH = np.array([0.5, 0.5, 0.5] * 3, np.float32)
STEP = 0.02                                               # the largest fingertip move per control step (m)


class ObjectBabble:
    """The hand's play with one object (chosen per episode): a smooth random walk of the fingertips, pulled to gather
    about the object when far from it, and a grasp reflex (closing past its side faces, then rising) that fires now and
    then once gathered. Nothing in it is task-specific: it reads the objects, not the task. Each fingertip gathers to a
    spot beside the object at the object's own height, a centimetre off its face (within `margin` of it), commanded
    straight there (gain 1, at most STEP a step). The first play (beside=False, gain=0.3) pulled the tips a third of the
    way toward the object's centre each step; the fingertips stop about a centimetre short of a downward command, so
    they settled some 5 cm up: on a 6.5 cm cube's side, but above towers' 3.5 cm blocks (a block moved in 1.6% of steps;
    now 31%, and pushing 48%, general 58%): OBS 5.151."""

    def __init__(self, E, rng, keep=0.9, sd=0.006, reflex=0.04, margin=0.0275, beside=True, gain=1.0):
        self.E, self.rng, self.keep, self.sd, self.reflex, self.margin = E, rng, keep, sd, reflex, margin
        self.beside, self.gain = beside, gain
        self.reset(1)

    def reset(self, n_movable):
        E = self.E
        self.target = self.rng.integers(0, max(n_movable, 1), E)
        self.p = np.zeros((E, 3, 3), np.float32); self.phase = np.zeros(E, int); self.t = np.zeros(E, int)
        self.depth = np.zeros(E, np.float32); self.rise = np.zeros(E, np.float32)

    def __call__(self, ob):
        E, tips = self.E, ob["tips"]
        self.p = self.keep * self.p + np.sqrt(1 - self.keep ** 2) * self.rng.normal(0, self.sd, self.p.shape)
        mv = self.p.copy()
        if ob["movable"].shape[1]:
            o = ob["movable"][np.arange(E), self.target]                                    # (E, 16)
            c, h = o[:, 3:6], o[:, 0] / 2
            rel = tips - c[:, None]; flat = rel.copy(); flat[..., 2] = 0
            u = flat / np.maximum(np.linalg.norm(flat, axis=-1, keepdims=True), 1e-3)
            if self.beside:                     # a spot beside the object at its own height, a centimetre off its face
                spot = c[:, None] + u * (h + 0.01)[:, None, None]; spot[..., 2] = c[:, None, 2]
                far = np.linalg.norm(tips - spot, axis=-1, keepdims=True) > self.margin
            else:                               # the first play (2026-10-16, gain 0.3): toward the centre
                spot = c[:, None]
                far = np.linalg.norm(tips - c[:, None], axis=-1, keepdims=True) > (h + self.margin)[:, None, None]
            mv = np.where(far, np.clip((spot - tips) * self.gain, -STEP, STEP), mv)
            fire = (self.phase == 0) & ~far[:, :, 0].any(1) & (self.rng.uniform(0, 1, E) < self.reflex)
            self.phase[fire] = 1; self.t[fire] = 0
            self.depth[fire] = self.rng.uniform(0.0, 0.014, int(fire.sum()))
            self.rise[fire] = self.rng.uniform(0.0, 0.01, int(fire.sum()))
            on = self.phase > 0
            if on.any():
                side = c[:, None] + u * (h - self.depth)[:, None, None]; side[..., 2] = c[:, None, 2]
                side[..., 2] += np.where(self.phase == 2, self.rise * np.maximum(self.t - 12, 0), 0)[:, None]
                mv = np.where(on[:, None, None], np.clip(side - tips, -STEP, STEP), mv)
                self.t[on] += 1
                self.phase[on & (self.t >= 12)] = 2
                self.phase[on & (self.t >= 60)] = 0
        return np.clip((tips + mv).reshape(E, 9), LOW, HIGH).astype(np.float32)


def physics_draws(lay, n, rng, spaces=None):
    """One episode's physics per world: each movable object's mass, the floor's and the stage's friction, drawn within
    each world's own intervention space (spaces[i] 'A' or 'B'; a protocol's world refuses the other space's values:
    1,129 of 1,280 draws across both were refused on 2026-10-16, OBS 5.151). None: space A for all."""
    out = []
    for i in range(n):
        (m_lo, m_hi), (f_lo, f_hi) = SPACE[(spaces or ["A"] * n)[i]]
        out.append({**{name: {"mass": float(rng.uniform(m_lo, m_hi))} for name in lay.names("movable")},
                    "floor_friction": float(rng.uniform(f_lo, f_hi)), "stage_friction": float(rng.uniform(f_lo, f_hi))})
    return out


def collect(pool, lay, rng, episodes, ep_len, log=print, task=None, worlds=None, spaces=SPACES, seed0=WORLD_SEED0):
    """Play `episodes` episodes in every world of `pool`; returns the record (dict of arrays). worlds: CausalWorld
    protocols to start each episode from (P10: everything varies within space A; seeds from seed0, apart from the
    tests'). spaces: the spaces a task without protocols draws its physics from ("A", or "A,B" as before)."""
    n = len(pool); babble = ObjectBabble(n, rng); rec = {k: [] for k in ("mov", "fix", "tips", "cmd", "mov2", "tips2")}
    refused = 0; spaces = [s for s in (spaces.split(",") if isinstance(spaces, str) else spaces) if s]
    for ep in range(episodes):
        seeds = [seed0 + ep * n + i for i in range(n)]
        names = [str(w) for w in rng.choice(worlds, n)] if (worlds and task in BENCH) else None   # plain str: the
        if names:                                                               # simulator's numpy 1 cannot unpickle
            O = pool.protocol(task, names, seeds)                               # numpy 2's str_
            own = [WORLD_SPACE.get(w, "A") for w in names]                     # each world its protocol's space
            ok, O2 = pool.intervene_subset(list(range(n)), physics_draws(lay, n, rng, own))
        else:                                                                   # no protocols (towers, general, ...):
            pool.reset(); O = pool.rest()                                       # the default structure (a new goal is a
            drawn = [str(s) for s in rng.choice(spaces, n)]                     # new structure with another number of
            ok, O2 = pool.physics_subset(list(range(n)), physics_draws(lay, n, rng, drawn))    # blocks), the robot
                                                                                # at rest, physics set directly: OBS 5.151
        refused += int((~np.asarray(ok, bool)).sum())
        O = np.where(np.asarray(ok, bool)[:, None], O2, O) if O2 is not None else O
        babble.reset(len(lay.names("movable")))
        for t in range(ep_len):
            ob = objects(O, lay); A = babble(ob)
            O2, _, _, _ = pool.step(A)
            ob2 = objects(O2, lay)
            rec["mov"].append(ob["movable"]); rec["fix"].append(ob["fixed"]); rec["tips"].append(ob["tips"])
            rec["cmd"].append(A - ob["tips"].reshape(n, 9)); rec["mov2"].append(ob2["movable"]); rec["tips2"].append(ob2["tips"])
            O = O2
        log(f"  episode {ep + 1}/{episodes}")
    out = {k: np.concatenate(v).astype(np.float32) for k, v in rec.items()}
    out["refused"] = np.array(refused)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="pushing,picking,stacking2,pick_and_place")
    ap.add_argument("--out", default="results/cw_objects5")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--ep", type=int, default=250)
    ap.add_argument("--seed", type=int, default=5150, help="the babble's and the physics' seed (each life its own)")
    ap.add_argument("--world_seed0", type=int, default=WORLD_SEED0, help="the first protocol world's seed (each life its own)")
    ap.add_argument("--worlds", default=WORLDS, help="protocols to start episodes from ('' = the task's default; "
                                                     "P10,P11 as before 2026-10-27: half of play in space B)")
    ap.add_argument("--spaces", default=SPACES, help="spaces a task without protocols draws physics from (A,B as before)")
    a = ap.parse_args()
    from step1.external.cw_client import CWPool
    import cw_pilot as P
    os.makedirs(a.out, exist_ok=True)
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    for task in a.tasks.split(","):
        rng = np.random.default_rng(a.seed + zlib.crc32(task.encode()) % 1000)   # str hash() differs per process
        pool = CWPool(a.n, {"task_generator_id": task}, P.WORLD)
        lay = pool.describe()
        log(f"{task}: movable {lay.names('movable')}, fixed {lay.names('fixed')}, goals {lay.names('goal')}")
        t0 = time.time()
        rec = collect(pool, lay, rng, a.episodes, a.ep, log=lambda *x: None, task=task,
                      worlds=[w for w in a.worlds.split(",") if w], spaces=a.spaces, seed0=a.world_seed0); pool.close()
        np.savez_compressed(os.path.join(a.out, f"{task}.npz"), **rec, movable=np.array(lay.names("movable")),
                            fixed=np.array(lay.names("fixed")), goals=np.array(lay.names("goal")))
        moved = float(np.abs(rec["mov2"][..., 3:6] - rec["mov"][..., 3:6]).sum(-1).mean() * 1000)
        log(f"{task}: {len(rec['mov'])} transitions in {time.time() - t0:.0f}s; objects moved {moved:.2f} mm a step on "
            f"average; physics refused {int(rec['refused'])}")


if __name__ == "__main__":
    main()
