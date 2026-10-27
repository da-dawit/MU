"""Unit checks for MU-3 with the gut and the parent on CausalWorld (cw_gut; its life, cw_think_life5 --mind gut; its
tests, cw_think_test5 --gut / --lesion / --lockbox) and for the fairness fixes in play, seconds on a CPU:
  PYTHONPATH=. python scripts/check_cw5_gut.py

The toy world (toy_pinch) behind CWPool's interface (check_mind3's FakePool), thought experiments and imagination in
toy physics (the learned models take their place on the box).
  habit    with an empty memory and nothing written (frozen), the mind with the gut is MU-3 v8, step for step, thought
           experiments and all, lesioned or not
  life     two tasks x two rounds x four robots lived (lifetime_gut): every try a story and felt instances in one
           memory, saved after every round; the worlds are space A's (P10, P10d), from the life's own world seed
  recall   a lifelong memory recalls the stories of like blocks; StoryMemory's eight-story window, where thousands of
           stories tie, lends nothing to a block whose like stories are old
  frozen   tested (cw_think_test5.gut_mind), the grown mind writes nothing, and the order of the worlds does not matter
  lesion   MU_LESION=gut removes the gut's say: a bad feeling no longer moves the choice, a sure gut no longer decides
           alone; with it, both do
  parent   a child's failed try calls its parent: the parent shows its good stories of that task once, never another
           task's, and shares the felt instances near the child's options, each once; the taught child then acts
           otherwise than the same child alone
  play     collect_objects5 plays in P10 only and draws space A's physics, by default; its worlds start at --world_seed0;
           the world model's --seed sets its weights
  seeds    the lockbox's worlds never met a development, play, D-world or life seed of any life
"""
from __future__ import annotations

import inspect, os, re, sys, tempfile, warnings
import numpy as np
import torch

warnings.filterwarnings("ignore", message="Converting a tensor with requires_grad")   # (train_objworld5's log line)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_think as TK                                        # noqa: E402
from step1.external import cw_gut as CG                                          # noqa: E402
from step1.external import cw_objworld as OW                                     # noqa: E402
from step1.external import mu_gut as MG                                           # noqa: E402
from step1.external import mu_mind as MM                                          # noqa: E402
from step1.external import mu_probe as MP                                         # noqa: E402
from step1.external import mu_story as MS                                         # noqa: E402
from step1.external.cw_objects import layout, objects                           # noqa: E402
from toy_pinch import Pinch, pinch_episode, gbox, NOFIX                          # noqa: E402
from toy_physics import ToyPhysics                                               # noqa: E402
import cw_think_life5 as L                                                     # noqa: E402
import cw_think_test5 as TT                                                    # noqa: E402

ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []
torch.manual_seed(0)
AIR = np.stack([gbox(0, 0, 0.15)]); mem = TK.Memory(); mem.write(pinch_episode()); toy = ToyPhysics(["free"])
ROBOT_K = ["time_left_for_task", "joint_positions", "joint_velocities", "end_effector_positions"]
STAGE_K = [f"tool_block_{f}" for f in ("size", "cartesian_position", "orientation", "linear_velocity", "angular_velocity")] \
    + [f"goal_block_{f}" for f in ("size", "cartesian_position", "orientation")]
KW = dict(n_recall=1, n_vary=3, H=20, hold_i=0.3)


def toy_sense(w):
    sd, _ = OW.box_sdf(w.tips, w.blk[:, None].expand(-1, 3, -1))
    f = ((sd - TK.TIP_R) < 0.003).float().numpy() * 2.0
    return {"tip_force": f, "tip_force_cube": f}


class FakePool:
    """CWPool's interface over the toy world (check_mind3's): a block to hold in the air. sag: how heavy the block is
    (0.03: too heavy to come up, so tries fail). Every reset's protocol names and seeds are recorded."""
    def __init__(self, E, sag=0.004):
        self.E, self.sag = E, sag; self.lay = layout(ROBOT_K, STAGE_K); self.w = None; self.worlds = []

    def __len__(self):
        return self.E

    def _obs(self):
        g = AIR[0]; b = self.w.blk.numpy()
        return np.concatenate([np.zeros((self.E, 19), np.float32), self.w.tips.numpy().reshape(self.E, 9), b,
                               np.repeat(g[None], self.E, 0)], 1).astype(np.float32)

    def protocol(self, task, names, seeds):
        self.worlds.append((list(names), list(seeds)))
        self.w = Pinch(self.E, [0.0, 0.0, 0.0325], sag=self.sag); return self._obs()

    def step(self, A, sense=False):
        self.w.step(A); O = self._obs()
        d = np.linalg.norm(self.w.blk[:, 3:6].numpy() - AIR[0, 3:6], axis=-1)
        info = [{"fractional_success": float(max(0.0, 1 - x / 0.05))} for x in d]
        out = (O, np.zeros(self.E), np.zeros(self.E, bool), info)
        return out + (toy_sense(self.w),) if sense else out

    def intervene_subset(self, idx, dicts):
        return np.ones(len(idx), bool), None

    def close(self):
        pass


def episode(mind, sag=0.004, steps=120, E=None, start=(0.0, 0.0, 0.0325), size=0.065):
    E = E or mind.E
    w = Pinch(E, list(start), sag=sag, size=size); mind.reset(w.ob(AIR, NOFIX)); A = []
    for t in range(steps):
        a = mind.act(w.ob(AIR, NOFIX)); A.append(a); w.step(a)
    if hasattr(mind, "finish"):
        mind.finish(w.ob(AIR, NOFIX))
    return np.stack(A)


def gut_mind(stories=None, gut=None, E=3, seed=1, task="toy", **kw):
    return CG.GutMind(toy, None, mem, E, stories=MS.StoryMemory() if stories is None else stories,
                      gut=MG.Gut() if gut is None else gut, task=task, rng=np.random.default_rng(seed), **{**KW, **kw})


# habit: an empty memory, nothing written (frozen) -> MU-3 v8, re-thinking included (a block too heavy to come up)
A0 = episode(TK.Thinker(toy, None, mem, 3, rng=np.random.default_rng(1), **KW), sag=0.03, steps=160)
A1 = episode(gut_mind(frozen=True, lesion=set()), sag=0.03, steps=160)
A2 = episode(gut_mind(frozen=True, lesion="gut"), sag=0.03, steps=160)
th = TK.Thinker(toy, None, mem, 3, rng=np.random.default_rng(1), **KW); episode(th, sag=0.03, steps=160)
res.append(ok(np.array_equal(A0, A1) and np.array_equal(A0, A2) and th.attempts.min() >= 2,
              f"habit: with an empty memory and nothing written, the mind with the gut gives MU-3 v8's targets exactly, "
              f"lesioned or not (3 robots x 160 steps, {int(th.attempts.sum())} tries thought through with thought "
              f"experiments and imagination in toy physics)"))

# life: two tasks (a light block, and one too heavy to come up) x two rounds x four robots
tmp = tempfile.mkdtemp()
pools = {"toyA": FakePool(4, sag=0.004), "toyB": FakePool(4, sag=0.03)}
lays = {t: p.lay for t, p in pools.items()}; logs = []
hist, stories, gut = L.lifetime_gut(pools, lays, ["toyA", "toyB"], toy, None, mem, tmp, rounds=2, W=4, seed=3,
                                     world_seed0=7_123_000, ep_len=60, log=logs.append)
st2, gut2, info2 = CG.load_mind(os.path.join(tmp, "gut_mind.pkl"))
seeds_used = [s for p in pools.values() for _, ss in p.worlds for s in ss]
names_used = {n for p in pools.values() for nn, _ in p.worlds for n in nn}
calls_B = sum(r["calls"] for r in hist if r["task"] == "toyB")
res.append(ok(len(hist) == 4 and len(stories) > 0 and len(gut) > len(stories) and len(st2) == len(stories)
              and len(gut2) == len(gut) and info2["rounds"] == 2 and calls_B > 0
              and sorted(seeds_used) == list(range(7_123_000, 7_123_000 + 16)) and names_used == {"P10", "P10d"}
              and os.path.exists(os.path.join(tmp, "history.json")),
              f"life: 2 tasks x 2 rounds x 4 robots lived: {len(stories)} stories and {len(gut)} felt instances in one "
              f"memory, saved and loaded whole after every round; {calls_B} failed tries with the heavy block called; "
              f"worlds {sorted(names_used)} (space A) with seeds {min(seeds_used)}-{max(seeds_used)}, from the life's "
              f"own world seed"))

# recall: ten old stories of a small block (6.5 cm), then 500 of a big one (10 cm), all of one structure
ob_s = Pinch(1, [0.0, 0.0, 0.0325]).ob(AIR, NOFIX); ob_b = Pinch(1, [0.0, 0.0, 0.05], size=0.10).ob(AIR, NOFIX)
g_s = MP.probe(toy, None, ob_s["movable"][0], ob_s["fixed"][0], ob_s["tips"][0])
life_m = MS.StoryMemory()
for i in range(510):
    small = i < 10
    st = MS.Story(g_s, roles={"target": 0}, sentence=[("pinch", "target"), ("lift", "target")], valence=1.0,
                  source=f"toy world 0 attempt {i}")
    st.info = dict(felt=dict(depth=0.010 if small else 0.020, load=0.0, hfrac=0.3, rate=0.004),
                   size=np.full(3, 0.065 if small else 0.10))
    life_m.write(st)
lend = {}
for name, cls in (("gut", CG.GutMind), ("story", MM.StoryThinker)):
    for sz, ob_ in (("small", ob_s), ("big", ob_b)):
        m = (cls(toy, None, mem, 1, stories=life_m, probe_model=toy, **KW) if cls is MM.StoryThinker
             else gut_mind(stories=life_m, E=1, frozen=True))
        m.reset(ob_); m.graph[0] = MP.probe(toy, None, ob_["movable"][0], ob_["fixed"][0], ob_["tips"][0])
        m._recall(ob_, 0, 0); lend[name, sz] = m.lent[0].get("depth")
mm = lambda d: "nothing" if d is None else f"{1000 * d:.1f} mm"
res.append(ok(lend["gut", "small"] is not None and abs(lend["gut", "small"] - 0.010) < 1e-4
              and abs(lend["gut", "big"] - 0.020) < 1e-4 and lend["story", "small"] is None,
              f"recall: over a life of 510 stories alike in structure, the small block is lent the small blocks' "
              f"squeeze ({mm(lend['gut', 'small'])}) and the big one the big blocks' ({mm(lend['gut', 'big'])}); "
              f"StoryMemory's eight-story window lends the small block {mm(lend['story', 'small'])} and the big one "
              f"{mm(lend['story', 'big'])} (the ten like stories are old)"))

# frozen: the grown mind tested on both tasks, in either order
n_s, n_g = len(st2), len(gut2)
tested = {}
for order in (("toyA", "toyB"), ("toyB", "toyA")):
    tm, _ = TT.gut_mind(tmp, toy, None, mem, 4, task="toy", **KW)
    for t in order:
        tm.rng = np.random.default_rng(0); tm.n_fast = tm.n_slow = 0          # as cw_think_test5 does per protocol
        p = FakePool(4, sag=pools[t].sag); ob = objects(p.protocol(t, ["P0"] * 4, [0] * 4), p.lay); tm.reset(ob)
        A = []
        for k in range(60):
            a = tm.act(ob); A.append(a); ob = objects(p.step(a)[0], p.lay)
        tm.finish(ob); tested[order, t] = (np.stack(A), tm.n_fast, tm.n_slow)
    unchanged = len(tm.stories) == n_s and len(tm.intuition) == n_g and tm.n_calls == 0
same = all(np.array_equal(tested[("toyA", "toyB"), t][0], tested[("toyB", "toyA"), t][0]) for t in ("toyA", "toyB"))
res.append(ok(unchanged and same and tm.frozen,
              f"frozen: tested on both tasks, the grown mind wrote nothing ({n_s} stories, {n_g} felt instances before "
              f"and after; no calls), and either order of the tasks gives the same targets (the gut alone "
              f"{tested[('toyA', 'toyB'), 'toyA'][1]} of {sum(tested[('toyA', 'toyB'), 'toyA'][1:])} decisions in toyA)"))

# lesion: a bad feeling about the habit's grip, and a sure good one
ob = Pinch(1, [0.0, 0.0, 0.0325]).ob(AIR, NOFIX)
fresh = gut_mind(E=1, seed=5, frozen=True); fresh.reset(ob); fresh.act(ob); c0 = fresh.chosen[0]
x0 = fresh._x(0, (0, c0["subgoal"], c0))
choice = {}
for name, v, n in (("bad", -1.0, 1), ("sure", 1.0, 12)):
    for les in ("", "gut"):
        g_ = MG.Gut()
        for _ in range(n):
            g_.write(x0, v, 1.0)
        m = gut_mind(gut=g_, E=1, seed=5, frozen=True, lesion=les); m.reset(ob); m.act(ob)
        choice[name, les] = (float(np.mean(m.chosen[0]["hfrac"])), float(m.chosen[0]["depth"]), m.n_fast, m.n_slow)
os.environ["MU_LESION"] = "gut"; env_off = gut_mind(E=1).gut_off; del os.environ["MU_LESION"]
base = (float(np.mean(c0["hfrac"])), float(c0["depth"]))
res.append(ok(choice["bad", ""][:2] != base and choice["bad", "gut"][:2] == base and choice["sure", ""][2] == 1
              and choice["sure", "gut"][2] == 0 and choice["sure", "gut"][:2] == base and env_off
              and not gut_mind(E=1).gut_off,
              f"lesion: one bad outcome with the grip at height {base[0]:.2f}, squeeze {1000 * base[1]:.1f} mm moves the "
              f"choice to {choice['bad', ''][0]:.2f}, {1000 * choice['bad', ''][1]:.1f} mm; lesioned, it stays; a sure "
              f"gut decides alone ({choice['sure', ''][2]} of 1), lesioned it never does (0 of 1, thought through); "
              f"MU_LESION=gut in the environment lesions it"))

# parent: the grown MU lived a light block in toyA (and toyT, a task the child never lives); the child, its block too
# heavy to come up in toyA, calls after each failed try
g_st, g_gut = MS.StoryMemory(), MG.Gut()
for t in ("toyA", "toyT", "toyA"):
    episode(gut_mind(stories=g_st, gut=g_gut, E=3, seed=2, task=t), sag=0.004, steps=80)
good_A = sum(s.valence >= MM.GOOD and s.source.startswith("toyA") for s in g_st.stories)
parent = CG.LifeParent(g_st, g_gut)
child = gut_mind(E=3, seed=4, task="toyA", parent=parent); A_P = episode(child, sag=0.03, steps=160)
alone = gut_mind(E=3, seed=4, task="toyA"); A_S = episode(alone, sag=0.03, steps=160)
shown = [s.source for s in child.stories.stories if s.source.startswith("the parent:")]
parent.answer(child, 0); again = parent.answer(child, 0)                        # the same call, twice more
first = int(np.argmax(np.abs(A_P - A_S).max((1, 2)) > 0)) if not np.array_equal(A_P, A_S) else -1
res.append(ok(child.n_calls > 0 and child.n_answered == child.n_calls and child.n_shown == good_A == len(shown)
              and child.n_shared > 0 and again == (0, 0) and all("toyT" not in s for s in shown)
              and alone.n_answered == 0 and first > 0,
              f"parent: the child called {child.n_calls} times; the parent showed its {good_A} good toyA stories once "
              f"(none of toyT's) and shared {child.n_shared} felt instances near the child's options, none twice (the "
              f"same call again shares {again[1]}); the taught child acts otherwise than the same child alone from "
              f"step {first} on"))

# play: space A only by default, each life its own worlds; the world model's seed
import collect_objects5 as CL                                                   # noqa: E402
import train_objworld5 as TR                                                    # noqa: E402
from step1.external import cw_objects as CO                                     # noqa: E402
blk6 = lambda n: [f"{n}_{f}" for f in ("type", "size", "cartesian_position", "orientation", "linear_velocity", "angular_velocity")]
blk4 = lambda n: [f"{n}_{f}" for f in ("type", "size", "cartesian_position", "orientation")]


class PlayPool:
    """One block and its goal; the fingertips go where commanded; every protocol, intervention and physics setting
    recorded."""
    def __init__(self, n):
        self.n, self.lay = n, CO.layout(ROBOT_K, blk6("tool_block") + blk4("goal_block"))
        self.worlds, self.physics = [], []

    def __len__(self):
        return self.n

    def describe(self):
        return self.lay

    def close(self):
        pass

    def reset(self, idx=None):
        O = np.zeros((self.n, self.lay.size), np.float32); L_ = self.lay.objects
        O[:, L_["tool_block"]["size"]] = 0.065; O[:, L_["tool_block"]["cartesian_position"]] = [0.0, 0.0, 0.0325]
        O[:, L_["tool_block"]["orientation"]] = [0, 0, 0, 1]; O[:, L_["goal_block"]["orientation"]] = [0, 0, 0, 1]
        O[:, self.lay.robot["end_effector_positions"]] = np.tile([0.0, 0.1, 0.05], 3)
        self.O = O; return O.copy()

    rest = reset

    def protocol(self, bench, names, seeds):
        self.worlds.append((list(names), list(seeds))); return self.reset()

    def intervene_subset(self, idx, dicts):
        self.physics += list(dicts); return np.ones(len(idx), bool), self.O[list(idx)]

    physics_subset = intervene_subset

    def step(self, A):
        self.O[:, self.lay.robot["end_effector_positions"]] = A
        return self.O.copy(), np.zeros(self.n), np.zeros(self.n, bool), [{} for _ in range(self.n)]


in_A = lambda ds: all(0.015 <= d["tool_block"]["mass"] <= 0.045 and 0.3 <= d["floor_friction"] <= 0.6
                      and 0.3 <= d["stage_friction"] <= 0.6 for d in ds)
pp = PlayPool(8)
CL.collect(pp, pp.lay, np.random.default_rng(0), 3, 4, log=lambda *x: None, task="pushing",
           worlds=[w for w in CL.WORLDS.split(",") if w], seed0=2_030_000)
names_p = {n for nn, _ in pp.worlds for n in nn}; seeds_p = sorted(s for _, ss in pp.worlds for s in ss)
pt = PlayPool(8); CL.collect(pt, pt.lay, np.random.default_rng(0), 3, 4, log=lambda *x: None, task="towers",
                             worlds=["P10"], spaces=CL.SPACES)
pb = PlayPool(8); CL.collect(pb, pb.lay, np.random.default_rng(0), 3, 4, log=lambda *x: None, task="towers",
                             worlds=["P10"], spaces="A,B")
src = inspect.getsource(CL.main)
rec = CL.collect(PlayPool(8), PlayPool(8).lay, np.random.default_rng(0), 2, 6, log=lambda *x: None, task="pushing",
                 worlds=["P10"])
fake = {k: torch.as_tensor(v) for k, v in rec.items() if k in ("mov", "fix", "tips", "cmd", "mov2")}
fake["d"] = OW.delta_objects(fake["mov"], fake["mov2"])
wts = [TR.train({"pushing": fake}, steps=1, dev="cpu", K=2, h=16, m=8, seed=s, log=lambda *x: None).state_dict()
       for s in (0, 0, 1)]
same_seed = all(torch.equal(wts[0][k], wts[1][k]) for k in wts[0]); other = any(not torch.equal(wts[0][k], wts[2][k]) for k in wts[0])
res.append(ok(CL.WORLDS == "P10" and CL.SPACES == "A" and "default=WORLDS" in src and "default=SPACES" in src
              and names_p == {"P10"} and seeds_p == list(range(2_030_000, 2_030_024)) and in_A(pp.physics)
              and in_A(pt.physics) and not in_A(pb.physics) and same_seed and other
              and "--seed" in inspect.getsource(TR.main),
              f"play: by default every episode starts from {sorted(names_p)} with space A's physics (and a task "
              f"without protocols draws A's: {len(pt.physics)} draws; with --spaces A,B some are B's, as before); its "
              f"worlds are seeds {seeds_p[0]}-{seeds_p[-1]} from --world_seed0; the world model's --seed sets its "
              f"weights (the same seed the same weights, another seed others)"))

# seeds: every life's play and life worlds, the development worlds and the lockbox's (as run_queue_cw5_gut.sh sets them)
q = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_queue_cw5_gut.sh")).read()
formulas = {"2000000 + 10000 * s", "2500000 + 10000 * s", "7000000 + 10000 * s", "7500000 + 10000 * s"}
in_queue = all(f.replace(" ", "") in re.sub(r"\s", "", q) for f in formulas)
dev = {s for p in TT.T.PROTOCOLS + TT.T.GOALS for s in TT.world_seeds(p, 100)}
lock = {s for p in TT.T.PROTOCOLS + TT.T.GOALS for s in TT.world_seeds(p, 50, lockbox=True)}
lives = {}
for s in range(10):                                         # play: 40 episodes x 64 worlds; life: 6 rounds x 4 tasks x 64
    lives[s] = {f"play{k}": set(range(base + 10000 * s, base + 10000 * s + 40 * 64))
                for k, base in (("G", 2_000_000), ("C", 2_500_000))}
    lives[s].update({f"life{k}": set(range(base + 10000 * s, base + 10000 * s + 6 * 4 * 64))
                     for k, base in (("G", 7_000_000), ("C", 7_500_000))})
used = [x for d in lives.values() for x in d.values()]
apart = all(not (a_ & b_) for i, a_ in enumerate(used) for b_ in used[i + 1:])
res.append(ok(in_queue and not (lock & dev) and all(9_000_000 <= x < 10_000_000 for x in lock)
              and all(not (lock & u) and not (dev & u) for u in used) and apart and len(lock) == 12 * 50 + 5 * 50,
              f"seeds: the lockbox's {len(lock)} worlds (9,000,000+) meet none of the {len(dev)} development worlds "
              f"and none of ten lives' play and life worlds, which meet each other nowhere (the queue's formulas)"))

# scripts: the queue's own commands, each script's main() with the stand-in simulator in CWPool's place
import contextlib, io, json, pickle                                             # noqa: E402
import step1.external.cw_client as CC                                          # noqa: E402
import report_cw5_gut as RP                                                    # noqa: E402
import train_hand5 as TH                                                       # noqa: E402


class StandIn(FakePool):
    """FakePool behind CWPool(n, task, world)'s signature; in "picking" the block is too heavy to come up."""
    def __init__(self, n, task, world, log=None, view=None):
        super().__init__(n, sag=0.03 if task["task_generator_id"] == "picking" else 0.004)

    def describe(self):
        return self.lay


def main_of(mod, *args, env=None):
    old, sys.argv = sys.argv, [mod.__file__, *map(str, args)]
    os.environ.update(env or {}); out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            mod.main()
    finally:
        sys.argv = old
        for k in env or {}:
            os.environ.pop(k, None)
    return out.getvalue()


d = tempfile.mkdtemp(); real_pool = CC.CWPool
try:
    CC.CWPool = lambda n, task, world, **k: PlayPool(n)
    main_of(CL, "--tasks", "pushing", "--n", 8, "--episodes", 2, "--ep", 5, "--out", f"{d}/play", "--seed", 7,
            "--world_seed0", 2_040_000)
    main_of(TR, "--data", f"{d}/play", "--tasks", "pushing", "--out", f"{d}/objworld_trained.pt", "--steps", 2, "--seed", 3)
    main_of(TH, "--data", f"{d}/play", "--tasks", "pushing", "--out", f"{d}/hand_trained.pt", "--steps", 2, "--seed", 3)
    trained = [torch.load(f"{d}/{f}_trained.pt", weights_only=False)["seed"] for f in ("objworld", "hand")]
    torch.manual_seed(0)                                       # tiny models for the minds (any models will do here)
    torch.save({"state": OW.ObjectWorld(K=2, h=16, m=8).state_dict(), "K": 2, "h": 16, "m": 8}, f"{d}/objworld.pt")
    torch.save({"state": OW.HandWorld(K=2, h=16, m=8).state_dict(), "K": 2, "h": 16, "m": 8}, f"{d}/hand.pt")
    pickle.dump(mem, open(f"{d}/felt.pkl", "wb"))
    CC.CWPool = StandIn
    life = ("--mind", "gut", "--smoke", "--tasks", "pushing,picking", "--model", f"{d}/objworld.pt", "--hand",
            f"{d}/hand.pt", "--plays", f"{d}/felt.pkl", "--hold_i", 0, "--tilt_grip", 0)
    main_of(L, *life, "--out", f"{d}/G1", "--seed", 0, "--world_seed0", 7_950_000)
    main_of(L, *life, "--out", f"{d}/P", "--seed", 1000, "--world_seed0", 7_960_000, "--parent", f"{d}/G1")
    test = ("--task", "pushing", "--protocols", "P0,P3", "--final", 4, "--ep", 30, "--model", f"{d}/objworld.pt",
            "--hand", f"{d}/hand.pt", "--out", f"{d}/tests", "--gut", f"{d}/P", "--plays", f"{d}/P/felt_memory.pkl")
    main_of(TT, *test, "--tag", "_P_s0")
    main_of(TT, *test, "--tag", "_P_nogut_s0", env={"MU_LESION": "gut"})
    main_of(TT, *test, "--tag", "_P_s0", "--lockbox")
    rep = main_of(RP, f"{d}/tests", "--tasks", "pushing")
finally:
    CC.CWPool = real_pool
hP = json.load(open(f"{d}/P/history.json")); logP = open(f"{d}/P/log.txt").read()
_, _, infoP = CG.load_mind(f"{d}/P/gut_mind.pkl")
tP = json.load(open(f"{d}/tests/think_pushing_P_s0.json")); tN = json.load(open(f"{d}/tests/think_pushing_P_nogut_s0.json"))
tL = json.load(open(f"{d}/tests/think_pushing_P_s0_lockbox.json"))
answered = sum(r["answered"] for r in hP); shared = sum(r["shared"] for r in hP)
res.append(ok(os.path.exists(f"{d}/play/pushing.npz") and trained == [3, 3] and len(hP) == 4 and "the parent:" in logP
              and answered > 0 and shared > 0 and infoP["parent"] == f"{d}/G1" and infoP["world_seed0"] == 7_960_000
              and os.path.exists(f"{d}/P/felt_memory.pkl") and list(tP) == ["P0", "P3"]
              and [tP[p]["seed0"] for p in tP] == [0, 30_000] and [tL[p]["seed0"] for p in tL] == [9_000_000, 9_030_000]
              and all(v["fast"] == 0 for v in tN.values()) and "what the gut buys" in rep and "lockbox" in rep,
              f"scripts: the queue's commands run through each script's main() on the stand-in: play "
              f"(collect_objects5), both models (seed {trained[0]} saved with them), a grown life and its child with "
              f"it as parent (cw_think_life5 --mind gut: {len(hP)} episodes; the heavy block's failed tries called and "
              f"the parent answered {answered} times, sharing {shared} felt instances), its "
              f"tests (cw_think_test5 --gut: development worlds from seed {tP['P0']['seed0']}, lockbox worlds from "
              f"{tL['P0']['seed0']} in their own file; MU_LESION=gut: the gut alone in 0 decisions) and the report"))

print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)
