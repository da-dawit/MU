"""Unit checks for learned grips on the TriFinger (cw_motor; the life, cw_think_life5 --grip learned; the tests,
cw_think_test5 on a life that learned its grips), seconds on a CPU:
  PYTHONPATH=. python scripts/check_cw5_motor.py

The toy world (toy_pinch) behind CWPool's interface (check_mind3's FakePool), thought experiments and imagination in
toy physics (the learned models take their place on the box).
  ranges     babbling covers every grip parameter's whole range (fingers, faces, place, height, squeeze, rate), most
             heights outside the designed clip; after a good grip is felt, babbling refines near it
  bad mark   a grip felt bad is not chosen again: by the motor gut alone, and in the mind (a try that failed is
             followed by a different grip)
  showing    a child that calls is shown how: its parent's felt grips reach its motor gut, each once, and its next grip
             is one its parent found good, unlike the same child alone
  designed   with --grip designed the life is stage 1's exactly (every action and every memory, step for step); its mind
             holds no motor gut and is tested as stage 1's
  learned    a life with learned grips plays first (every grip babbled), then chooses, feeling every try; frozen at
             test its motor gut learns nothing; the gut chooses alone where it is sure; lesioned it never does
  scripts    the queue's learned commands run through each script's main() on the stand-in: the grown life and its
             child shown how, the tests (lesioned and the lockbox) and the report's new comparisons
  seeds      the learned lives' worlds (the upper half of each life's seeds) meet no other world of any life
"""
from __future__ import annotations

import contextlib, inspect, io, json, os, pickle, re, sys, tempfile, warnings
import numpy as np
import torch

warnings.filterwarnings("ignore", message="Converting a tensor with requires_grad")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_think as TK                                        # noqa: E402
from step1.external import cw_gut as CG                                          # noqa: E402
from step1.external import cw_motor as CM                                        # noqa: E402
from step1.external import cw_objworld as OW                                     # noqa: E402
from step1.external import mu_gut as MG                                           # noqa: E402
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
    """CWPool's interface over the toy world (check_mind3's): a block to hold in the air (sag 0.03: too heavy to come
    up). Every step's commands are recorded."""
    def __init__(self, E, sag=0.004):
        self.E, self.sag = E, sag; self.lay = layout(ROBOT_K, STAGE_K); self.w = None; self.A = []; self.worlds = []

    def __len__(self):
        return self.E

    def describe(self):
        return self.lay

    def _obs(self):
        return np.concatenate([np.zeros((self.E, 19), np.float32), self.w.tips.numpy().reshape(self.E, 9),
                               self.w.blk.numpy(), np.repeat(AIR[0][None], self.E, 0)], 1).astype(np.float32)

    def protocol(self, task, names, seeds):
        self.worlds.append((list(names), list(seeds)))
        self.w = Pinch(self.E, [0.0, 0.0, 0.0325], sag=self.sag); return self._obs()

    def step(self, A, sense=False):
        self.A.append(np.asarray(A).copy()); self.w.step(A); O = self._obs()
        d = np.linalg.norm(self.w.blk[:, 3:6].numpy() - AIR[0, 3:6], axis=-1)
        out = (O, np.zeros(self.E), np.zeros(self.E, bool), [{"fractional_success": float(max(0.0, 1 - x / 0.05))} for x in d])
        return out + (toy_sense(self.w),) if sense else out

    def intervene_subset(self, idx, dicts):
        return np.ones(len(idx), bool), None

    def close(self):
        pass


def episode(mind, sag=0.004, steps=120):
    w = Pinch(mind.E, [0.0, 0.0, 0.0325], sag=sag); mind.reset(w.ob(AIR, NOFIX)); A = []
    for t in range(steps):
        a = mind.act(w.ob(AIR, NOFIX)); A.append(a); w.step(a)
    mind.finish(w.ob(AIR, NOFIX))
    return np.stack(A)


def grip_mind(E=3, seed=1, task="toy", **kw):
    kw.setdefault("stories", MS.StoryMemory()); kw.setdefault("gut", MG.Gut())
    return CM.GripMind(toy, None, mem, E, task=task, rng=np.random.default_rng(seed), **{**KW, **kw})


# ranges: what babbling may try, and refining near a good grip
rng = np.random.default_rng(0); m0 = CM.GripMotor(); x0 = np.zeros(8)
draws = [m0.babble(x0, rng) for _ in range(3000)]
span = lambda vals, r: (min(vals) - r[0]) / (r[1] - r[0]) < 0.03 and (r[1] - max(vals)) / (r[1] - r[0]) < 0.03
cover = {"lat": span([v for d in draws for v in d["lat"]], CM.LAT), "h": span([d["h"] for d in draws], CM.HFRAC),
         "depth": span([d["depth"] for d in draws], CM.DEPTH), "rate": span([d["rate"] for d in draws], CM.RATE)}
discrete = ({d["pair"] for d in draws}, {d["third"] for d in draws}, {d["axis"] for d in draws})
outside = np.mean([not (0.2 <= d["h"] <= 0.5) for d in draws])
good = dict(pair=1, third=0, axis=0, lat=np.zeros(3), h=0.8, depth=0.02, rate=0.01)
m0.feel(x0, good, 1.0)
near = [m0.babble(x0, rng) for _ in range(1000)]
alike = lambda ds: np.mean([d["pair"] == 1 and abs(d["h"] - 0.8) < 0.25 and abs(d["depth"] - 0.02) < 0.005 for d in ds])
refined, by_chance = alike(near), alike(draws)
toy_play = grip_mind(E=16, seed=3, playing=True); episode(toy_play, steps=60)
tried_h = [th["h"] for _, th, _ in toy_play.motor.tried]
res.append(ok(all(cover.values()) and discrete == ({0, 1, 2}, {0, 1}, {0, 1}) and outside > 0.75
              and refined > 3 * by_chance and min(tried_h) < 0.0 and max(tried_h) > 0.6,
              f"ranges: 3000 babbled grips span every range to within 3% (place along the face {CM.LAT}, height "
              f"{CM.HFRAC}, squeeze {CM.DEPTH} m, rate {CM.RATE} m a step), all three pinching pairs, a third finger or "
              f"not, natural or turned faces; {outside:.0%} of heights lie outside the designed clip 0.2-0.5; after one "
              f"good grip, {refined:.0%} of draws lie near it (by chance {by_chance:.0%}; new grips {CM.EXPLORE:.0%}); in a "
              f"play episode the heights tried ran from {min(tried_h):.2f} to {max(tried_h):.2f}"))

# bad mark: by the motor gut alone, and in the mind
g0 = dict(pair=0, third=0, axis=0, lat=np.zeros(3), h=0.3, depth=0.01, rate=0.004)
m1 = CM.GripMotor(); first = m1.choose(x0, np.random.default_rng(1), remembered=[g0])
m1.feel(x0, g0, -1.0); after = m1.choose(x0, np.random.default_rng(1), remembered=[g0])
same = lambda a, b: a["pair"] == b["pair"] and a["axis"] == b["axis"] and a["third"] == b["third"] and abs(a["h"] - b["h"]) < 1e-9
mind_b = grip_mind(E=1, seed=2); w_ = Pinch(1, [0.0, 0.0, 0.0325], grip_need=0.02); mind_b.reset(w_.ob(AIR, NOFIX))
for t in range(400):                                          # a slippery block: a pinch holds only pressed deep
    w_.step(mind_b.act(w_.ob(AIR, NOFIX)))
mind_b.finish(w_.ob(AIR, NOFIX))
tries = [(th, v) for _, th, v in mind_b.motor.tried]
after_bad = [not same(tries[k][0], tries[k + 1][0]) for k in range(len(tries) - 1) if tries[k][1] < 0]
res.append(ok(same(first, g0) and not same(after, g0) and len(after_bad) >= 2 and all(after_bad),
              f"bad mark: the motor gut picks the remembered grip, and after it is felt bad (x MARK {CM.MM.MARK:.0f}) "
              f"another; in the mind, at a slippery block {len(tries)} tries ("
              + ", ".join(f"{v:+.1f}" for _, v in tries) + f"): each of the {len(after_bad)} felt bad was followed by "
              f"a different grip"))

# showing how: the parent lifted light blocks with its learned grips; the child's block is too heavy to come up
p_motor, p_st, p_gut = CM.GripMotor(), MS.StoryMemory(), MG.Gut()
for k, play in enumerate((True, True, False, False)):
    episode(grip_mind(E=4, seed=10 + k, motor=p_motor, playing=play, stories=p_st, gut=p_gut, task="toyA"), steps=100)
parent = CM.GripParent(p_st, p_gut, p_motor)
good_p = [th for _, th, v in p_motor.tried if v > 0.5]
child = grip_mind(E=3, seed=4, task="toyA", parent=parent); A_P = episode(child, sag=0.03, steps=160)
alone = grip_mind(E=3, seed=4, task="toyA"); A_S = episode(alone, sag=0.03, steps=160)
x_c = child.chosen[0]["x"]; again = parent.show_how(child, x_c)
from_parent = [c["grip"] for c in child.chosen if c is not None and any(same(c["grip"], g) for g in good_p)]
res.append(ok(child.n_calls > 0 and child.n_how > 0 and again == 0 and not np.array_equal(A_P, A_S)
              and len(from_parent) > 0 and alone.n_how == 0,
              f"showing: the child called {child.n_calls} times and was shown {child.n_how} of its parent's felt grips "
              f"(none twice: the same call again shows {again}); {len(from_parent)} of its 3 worlds then grip as the "
              f"parent found good, and it acts otherwise than the same child alone"))

# designed: lifetime_gut with --grip designed against stage 1's own loop (GutMind per episode), step for step
def stage1(pools, tasks, out):
    """Stage 1's life, as it was written (cw_think_life5.lifetime_gut before learned grips)."""
    rng_ = np.random.default_rng(3); stories, gut = MS.StoryMemory(), MG.Gut(); ctr = [7_123_000]
    for r in range(2):
        for ti, t in enumerate(tasks):
            mind = CG.GutMind(toy, None, mem, 4, stories=stories, gut=gut, task=t, parent=None, device="cpu",
                              rng=np.random.default_rng(3 + 100 * r + ti), hold_i=0.0, tilt_grip=False)
            s = list(range(ctr[0], ctr[0] + 4)); ctr[0] += 4
            L.live_gut(pools[t], pools[t].lay, t, mind, rng_, ["P10" if i % 2 else "P10d" for i in range(4)], s, 60,
                       0.3, 0.0, lambda *x: None)
    return stories, gut


ref = {"toyA": FakePool(4, 0.004), "toyB": FakePool(4, 0.03)}; st_r, gut_r = stage1(ref, ["toyA", "toyB"], None)
new = {"toyA": FakePool(4, 0.004), "toyB": FakePool(4, 0.03)}; tmp = tempfile.mkdtemp()
_, st_n, gut_n = L.lifetime_gut(new, {t: p.lay for t, p in new.items()}, ["toyA", "toyB"], toy, None, mem, tmp, rounds=2,
                                W=4, seed=3, world_seed0=7_123_000, ep_len=60, log=lambda *x: None, grip="designed")
acts_same = all(np.array_equal(np.stack(ref[t].A), np.stack(new[t].A)) for t in ref)
mem_same = ([s_.valence for s_ in st_r.stories] == [s_.valence for s_ in st_n.stories]
            and np.array_equal(np.stack(gut_r.X), np.stack(gut_n.X)) and gut_r.v == gut_n.v and gut_r.w == gut_n.w)
tm_d, info_d = TT.gut_mind(tmp, toy, None, mem, 4, task="toyA")
hist_d = json.load(open(os.path.join(tmp, "history.json")))
cli = inspect.getsource(L.main)
res.append(ok(acts_same and mem_same and CG.load_motor(os.path.join(tmp, "gut_mind.pkl")) is None
              and type(tm_d) is CG.GutMind and not any("stage" in r for r in hist_d) and "grip" not in info_d
              and 'add_argument("--grip", default="designed"' in cli,
              f"designed: --grip designed (the default) lives stage 1's life exactly: every command of "
              f"{sum(len(p.A) for p in new.values())} steps x 4 robots and all {len(st_n)} stories and {len(gut_n)} felt "
              f"instances the same; no motor gut is saved, and its test mind is stage 1's GutMind"))

# learned: play first, then chosen; every try felt; frozen at test; the gut alone where it is sure; the lesion
lp = {"toyA": FakePool(4, 0.004), "toyB": FakePool(4, 0.03)}; tmpL = tempfile.mkdtemp()
hist_l, st_l, gut_l = L.lifetime_gut(lp, {t: p.lay for t, p in lp.items()}, ["toyA", "toyB"], toy, None, mem, tmpL,
                                     rounds=2, W=4, seed=5, world_seed0=7_128_000, ep_len=60, log=lambda *x: None,
                                     grip="learned", grip_play=2, play_tasks=["toyA"])
motor_l = CG.load_motor(os.path.join(tmpL, "gut_mind.pkl"))
stages = [r["stage"] for r in hist_l]; felt_all = sum(r["felt"] for r in hist_l)
outcome = {}
for les in ("", "gut"):
    tm, info_l = TT.gut_mind(tmpL, toy, None, mem, 4, task="toyA", lesion=les, **KW)
    n0 = len(tm.motor); fp = FakePool(4, 0.004); ob = objects(fp.protocol("toyA", ["P0"] * 4, [0] * 4), fp.lay)
    tm.rng = np.random.default_rng(0); tm.reset(ob)
    for k in range(60):
        ob = objects(fp.step(tm.act(ob))[0], fp.lay)
    tm.finish(ob)
    outcome[les] = (type(tm) is CM.GripMind and tm.frozen, len(tm.motor) == n0, tm.n_motor_fast, tm.n_fast)
res.append(ok(stages == ["play", "play", "life", "life", "life", "life"] and felt_all > 0 and motor_l is not None
              and len(motor_l) == felt_all and info_l.get("grip") == "learned" and outcome[""][:2] == (True, True)
              and outcome[""][2] > 0 and outcome["gut"][:2] == (True, True) and outcome["gut"][2:] == (0, 0)
              and any("grip" in s_.info for s_ in st_l.stories),
              f"learned: {stages.count('play')} episodes of play, then {stages.count('life')} of the life; {felt_all} "
              f"tries felt and remembered with the mind (stories keep the grip they were done with); tested frozen, "
              f"its motor gut learned nothing and chose alone {outcome[''][2]} times; lesioned, never ({outcome['gut'][2]})"))

# scripts: the queue's learned commands, through each script's main() with the stand-in in CWPool's place
import step1.external.cw_client as CC                                          # noqa: E402
import report_cw5_gut as RP                                                    # noqa: E402


class StandIn(FakePool):
    """FakePool behind CWPool(n, task, world)'s signature; in "picking" the block is too heavy to come up."""
    def __init__(self, n, task, world, log=None, view=None):
        super().__init__(n, sag=0.03 if task["task_generator_id"] == "picking" else 0.004)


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
    torch.manual_seed(0)
    torch.save({"state": OW.ObjectWorld(K=2, h=16, m=8).state_dict(), "K": 2, "h": 16, "m": 8}, f"{d}/objworld.pt")
    torch.save({"state": OW.HandWorld(K=2, h=16, m=8).state_dict(), "K": 2, "h": 16, "m": 8}, f"{d}/hand.pt")
    pickle.dump(mem, open(f"{d}/felt.pkl", "wb"))
    CC.CWPool = StandIn
    life = ("--mind", "gut", "--smoke", "--tasks", "pushing,picking", "--model", f"{d}/objworld.pt", "--hand",
            f"{d}/hand.pt", "--plays", f"{d}/felt.pkl", "--hold_i", 0, "--tilt_grip", 0)
    learned = ("--grip", "learned", "--play_tasks", "pushing,picking")
    main_of(L, *life, *learned, "--grip_play", 2, "--out", f"{d}/G1L", "--seed", 0, "--world_seed0", 7_955_000)
    main_of(L, *life, *learned, "--grip_play", 1, "--out", f"{d}/PL", "--seed", 1000, "--world_seed0", 7_965_000,
            "--parent", f"{d}/G1L")
    main_of(L, *life, "--out", f"{d}/P", "--seed", 1000, "--world_seed0", 7_960_000)              # designed, alone
    test = ("--task", "pushing", "--protocols", "P0,P3", "--final", 4, "--ep", 30, "--model", f"{d}/objworld.pt",
            "--hand", f"{d}/hand.pt", "--out", f"{d}/tests")
    main_of(TT, *test, "--gut", f"{d}/PL", "--tag", "_PL_s0")
    main_of(TT, *test, "--gut", f"{d}/PL", "--tag", "_PL_nogut_s0", env={"MU_LESION": "gut"})
    main_of(TT, *test, "--gut", f"{d}/PL", "--tag", "_PL_s0", "--lockbox")
    main_of(TT, *test, "--gut", f"{d}/P", "--tag", "_P_s0")
    rep = main_of(RP, f"{d}/tests", "--tasks", "pushing")
finally:
    CC.CWPool = real_pool
hPL = json.load(open(f"{d}/PL/history.json")); logPL = open(f"{d}/PL/log.txt").read()
tPL = json.load(open(f"{d}/tests/think_pushing_PL_s0.json")); tN = json.load(open(f"{d}/tests/think_pushing_PL_nogut_s0.json"))
tL = json.load(open(f"{d}/tests/think_pushing_PL_s0_lockbox.json"))
how = sum(r["how"] for r in hPL); plays = sum(r["stage"] == "play" for r in hPL)
res.append(ok(plays == 2 and how > 0 and "felt grips" in logPL and all("motor_fast" in v for v in tPL.values())
              and all(v["motor_fast"] == 0 and v["fast"] == 0 for v in tN.values())
              and [tL[p]["seed0"] for p in tL] == [9_000_000, 9_030_000]
              and "learned against designed grips (PL - P)" in rep and "what the gut buys, grips learned" in rep,
              f"scripts: through each main(): a grown life with learned grips (cw_think_life5 --grip learned, its play "
              f"first), its child with it as parent ({plays} play episodes; at the heavy block's calls shown how "
              f"{how} times), a designed child, their tests (development worlds; MU_LESION=gut: the gut alone in 0 "
              f"decisions; the lockbox in its own file) and the report, with learned against designed grips"))

# seeds: each life's learned half (as run_queue_cw5_gut.sh sets it) against everything else
q = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_queue_cw5_gut.sh")).read()
in_queue = "ws=$((ws+5000))" in re.sub(r"\s", "", q) and "7000000+10000*s" in re.sub(r"\s", "", q)
dev = {s for p in TT.T.PROTOCOLS + TT.T.GOALS for s in TT.world_seeds(p, 100)}
lock = {s for p in TT.T.PROTOCOLS + TT.T.GOALS for s in TT.world_seeds(p, 50, lockbox=True)}
used = []
for s in range(10):                     # designed lives up to 6 rounds x 4 tasks; learned ones also 3 play rounds x 2
    for base in (2_000_000, 2_500_000):
        used.append(set(range(base + 10000 * s, base + 10000 * s + 40 * 64)))
    for base in (7_000_000, 7_500_000):
        used.append(set(range(base + 10000 * s, base + 10000 * s + 6 * 4 * 64)))
        used.append(set(range(base + 10000 * s + 5000, base + 10000 * s + 5000 + (6 * 4 + 3 * 2) * 64)))
apart = all(not (a_ & b_) for i, a_ in enumerate(used) for b_ in used[i + 1:])
res.append(ok(in_queue and apart and all(not (u & lock) and not (u & dev) for u in used),
              "seeds: every life's learned-grip lives draw their worlds from the upper half of its seeds (+5,000): they "
              "meet no designed life, no play, no development world and no lockbox world, over ten lives"))

print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)
