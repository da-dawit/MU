"""Unit checks for MU-3 with a body and emotion (cw_mind3; ADR-E57; seconds on a CPU):
  PYTHONPATH=. python scripts/check_mind3.py

  habit      the fixed mind, with its body and feeling running beside it, acts exactly as MU-3 v8 (the same targets at
             every step, imagining in learned models)
  feeling    its input is MU v4's 36 then MU-3's own 11, someone-there second last and age last, all finite; the feeling
             runs on it; the test body is felt, never obeyed
  think      deeper thought imagines more member-steps, shallower fewer
  risk       cautious moves slower and squeezes deeper than bold; in a world, bold reaches the goal first
  commit     holding, a stalled plan is kept (no re-think); free, it is thought again
  jump       letting go re-thinks at once, hotter
  plast      fast writes a slip's squeeze twice as strongly as calm
  learns     in a toy life where only caution changes the body's future, the forecasts choose caution and keep the
             habit for every other act (safe kappa 2)
  hold       with the felt weight held (hold_i), a heavy block that sinks in the carry is held up at its goal
  life       MU-3's life runs end to end on a fake simulator (the toy world behind CWPool's interface): two tasks, two
             rounds with bodies, parent and shifts, the food calibrated, emotion fitted and pooled, saved, loaded, and
             tested as cw_think_test5 tests it
"""
from __future__ import annotations

import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_think as TK                                        # noqa: E402
from step1.external import cw_mind3 as M3                                        # noqa: E402
from step1.external import cw_mu4 as M4                                          # noqa: E402
from step1.external import cw_objworld as OW                                     # noqa: E402
from toy_pinch import Pinch, pinch_episode, gbox, WALL, NOFIX                    # noqa: E402

ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []
torch.manual_seed(0)
mem = TK.Memory(); mem.write(pinch_episode())
AIR, FLOOR = np.stack([gbox(0, 0, 0.15)]), np.stack([gbox(0, 0.09, 0.0325)])


def toy_sense(w):
    """The toy's touch: 2 N on each fingertip touching the block."""
    sd, _ = OW.box_sdf(w.tips, w.blk[:, None].expand(-1, 3, -1))
    f = ((sd - TK.TIP_R) < 0.003).float().numpy() * 2.0
    return {"tip_force": f, "tip_force_cube": f}


def run(mind, w, goal, fix, steps, body=None, feel=True):
    """Act in the toy world; with a body, feel every step. Returns the targets (steps, E, 9)."""
    out = []
    for t in range(steps):
        ob = w.ob(goal, fix)
        a = mind.act(ob, body.state() if body is not None else None) if isinstance(mind, M3.Mind3) else mind.act(ob)
        w.step(a); out.append(a)
        if body is not None and feel:
            ob2 = w.ob(goal, fix); sense = toy_sense(w)
            fs = np.zeros(w.B, np.float32)
            felt = body.step(M3.tip_obs(ob["tips"]), a, M3.tip_obs(ob2["tips"]), sense, fs, mind.think_now, call=mind.call)
            mind.observe(ob, a, ob2, felt=felt, sense=sense)
    return np.stack(out)


def models():
    torch.manual_seed(0)
    return OW.ObjectWorld(K=2, h=32, m=16), OW.HandWorld(K=2, h=32, m=16)


# habit: the fixed mind is MU-3 v8, with its body and feeling beside it
worst = 0.0
for start, goal, fix in (([0.0, -0.09, 0.0325], FLOOR, WALL), ([0.0, 0.0, 0.0325], AIR, NOFIX)):
    wm, hm = models()
    base = TK.Thinker(wm, hm, mem, 3, n_recall=2, n_vary=2, H=15, rng=np.random.default_rng(1))
    w0 = Pinch(3, start); base.reset(w0.ob(goal, fix)); A0 = run(base, w0, goal, fix, 150)
    wm, hm = models()
    aff = M4.Affect(nx=M3.NX3, nc=1)
    mind = M3.Mind3(wm, hm, mem, 3, affect=aff, fixed=True, n_recall=2, n_vary=2, H=15, rng=np.random.default_rng(1))
    w1 = Pinch(3, start); body = M3.TestBody(3, M4.BodyParams()); body.standard()
    mind.reset(w1.ob(goal, fix)); A1 = run(mind, w1, goal, fix, 150, body=body)
    worst = max(worst, float(np.abs(A0 - A1).max()))
res.append(ok(worst == 0.0, f"habit: the fixed mind, feeling its body every step, gives MU-3 v8's targets exactly (largest "
              f"difference {worst:.1e} m over 2 worlds x 3 robots x 150 steps, imagining in learned models)"))

# feeling: the input's layout, the feeling on it, the test body
x = mind.x_last; mind.present[:] = 1.0
x2 = mind.observe(w1.ob(AIR, NOFIX), A1[-1], w1.ob(AIR, NOFIX), felt=None, sense=toy_sense(w1))
tb = M3.TestBody(2, M4.BodyParams()); tb.standard(); tb.e[:] = 0.0005
O_ = M3.tip_obs(np.repeat(Pinch(1, [0, 0, 0.0325]).tips.numpy(), 2, 0)); A_ = O_[:, M3.TIP] + 0.01
for _ in range(5):
    tb.step(O_, A_, O_, None, np.zeros(2), np.zeros(2))
res.append(ok(x.shape == (3, 47) and np.isfinite(x).all() and np.allclose(x2[:, -2], 1.0) and
              np.allclose(x2[:, -1], M4.LIFE / M4.LIFE) and x2[:, M3.X_EXTRA:M3.X_EXTRA + 7].sum(1).tolist() == [1, 1, 1]
              and torch.isfinite(mind.zv).all() and bool(tb.alive.all()) and np.array_equal(tb.execute(O_, A_), A_),
              f"feeling: input of {x.shape[1]} (MU v4's 36, MU-3's phase 7 and events 4, then someone-there and age), "
              "finite; the feeling runs on it; the test body starves yet still moves the hand as commanded"))

# think: tiers of thought
img = []
for k in range(3):
    wm, hm = models()
    m_ = M3.Mind3(wm, hm, mem, 1, fixed=True, fixed_acts=[k, 1, 0, 0, 0, 0]); w_ = Pinch(1, [0.0, 0.0, 0.0325])
    m_.reset(w_.ob(AIR, NOFIX)); run(m_, w_, AIR, NOFIX, 1); img.append(float(m_.imagined[0]))
res.append(ok(img[0] < img[1] < img[2], f"think: imagined member-steps at the first thought {img} (shallow, habit, deep)"))

# risk: the body's manner, in the controller and in a world
blk = torch.as_tensor(np.stack([np.r_[gbox(0, 0, 0.0325), np.zeros(6, np.float32)]]))
face, _ = TK.map_grip(pinch_episode(), blk[0].numpy(), Pinch(1, [0, 0, 0]).tips.numpy()[0])
plan = TK.Plan(face=torch.as_tensor(face)[None], lat=torch.zeros(1, 3), hfrac=torch.full((1, 3), 0.2),
               depth=torch.tensor([0.01]), rate=torch.tensor([0.004]), goal=torch.tensor([[0.1, 0.0, 0.15]]),
               carry_z=torch.tensor([0.15]), release=torch.tensor([False]), block=torch.tensor([0]),
               safe_z=torch.tensor([-1.0]), use=torch.as_tensor(face >= 0)[None])
p, n_ = TK.grip_points(blk, plan.face, plan.lat, plan.hfrac); tips = p + n_ * TK.TIP_R
args = (torch.tensor([TK.CARRY]), torch.tensor([5]), plan, blk, tips, tips.clone(), torch.tensor([0.0325]))
mv = {}; sq = {}
for k in (0, 2):
    t_, _, _, _ = TK.controller(*args, speed=torch.tensor([M3.SPEED[k]]), firm=torch.tensor([M3.FIRM[k]]))
    d = t_.view(1, 3, 3) - tips
    mv[k] = float(d[0, plan.use[0], 0].mean())                                  # toward the goal (+x)
    sq[k] = float((-(d[0, plan.use[0], 0:2] * n_[0, plan.use[0], 0:2]).sum(-1)).mean())   # into the faces
t_n, _, _, _ = TK.controller(*args); t_1, _, _, _ = TK.controller(*args, speed=torch.ones(1), firm=torch.ones(1))
steps_to = {}
for k in (0, 1, 2):
    m_ = M3.Mind3(None, None, mem, 1, fixed=True, fixed_acts=[1, k, 0, 0, 0, 0], imagine_on=False)
    w_ = Pinch(1, [0.0, 0.0, 0.0325]); m_.reset(w_.ob(AIR, NOFIX)); steps_to[k] = None
    for t in range(250):
        w_.step(m_.act(w_.ob(AIR, NOFIX)))
        if np.linalg.norm(w_.blk[0, 3:6].numpy() - AIR[0, 3:6]) < 0.015:
            steps_to[k] = t; break
res.append(ok(mv[2] < mv[0] and sq[2] > sq[0] and torch.equal(t_n, t_1) and None not in steps_to.values()
              and steps_to[0] <= steps_to[1] <= steps_to[2] and steps_to[0] < steps_to[2],
              f"risk: carrying, cautious moves {mv[2] * 1000:.1f} mm a step and presses {sq[2] * 1000:.1f} mm, bold "
              f"{mv[0] * 1000:.1f} and {sq[0] * 1000:.1f}; neutral is the habit exactly; holding a block up to its goal "
              f"takes bold {steps_to[0]}, neutral {steps_to[1]}, cautious {steps_to[2]} steps"))

# commit: a block too heavy to come up (its sag beyond any lead): free thinks again, hold keeps at it
att = {}
for k in (0, 1):
    m_ = M3.Mind3(None, None, mem, 1, fixed=True, fixed_acts=[1, 1, 0, k, 0, 0], imagine_on=False)
    w_ = Pinch(1, [0.0, 0.0, 0.0325], sag=0.03); m_.reset(w_.ob(AIR, NOFIX))
    run(m_, w_, AIR, NOFIX, 160); att[k] = (int(m_.attempts[0]), set(m_.events[0]))
res.append(ok(att[0][0] >= 2 and "stuck" in att[0][1] and att[1][0] == 1 and "persist" in att[1][1],
              f"commit: stalled, the free mind thought again ({att[0][0]} attempts), the holding one kept its plan "
              f"({att[1][0]} attempt; events {sorted(att[1][1])})"))

# jump: let go and think again, hotter
m_ = M3.Mind3(None, None, mem, 1, fixed=True, fixed_acts=[1, 1, 0, 0, 0, 1], imagine_on=False)
w_ = Pinch(1, [0.0, 0.0, 0.0325]); m_.reset(w_.ob(AIR, NOFIX)); run(m_, w_, AIR, NOFIX, 35)
res.append(ok(m_.attempts[0] == 4 and m_.jumps[0] == 3 and m_.temperature[0] > 0,
              f"jump: letting go at every decision after the first thought: {int(m_.attempts[0])} attempts, "
              f"{int(m_.jumps[0])} jumps, thought's temperature {m_.temperature[0]:.2f}"))

# plast: a slip's squeeze written calm or fast
inc = {}
for k in (0, 1):
    m_ = M3.Mind3(None, None, mem, 1, fixed=True, fixed_acts=[1, 1, k, 0, 0, 0], imagine_on=False)
    w_ = Pinch(1, [0.0, 0.0, 0.0325]); ob = w_.ob(AIR, NOFIX); m_.reset(ob); m_.act(ob)
    d0 = float(m_.plan.depth[0]); m_.phase[:] = TK.LIFT; m_.rose[:] = True
    blk_ = torch.as_tensor(ob["movable"][:, 0]); off = torch.zeros(1, 3, dtype=torch.bool)
    for _ in range(2):
        m_._feel(ob, blk_, torch.tensor([TK.LIFT]), off, torch.zeros(1))
    inc[k] = float(m_.plan.depth[0]) - d0
res.append(ok(abs(inc[0] - 0.001) < 1e-6 and abs(inc[1] - 0.002) < 1e-6,
              f"plast: a slip deepens the squeeze {inc[0] * 1000:.1f} mm calm, {inc[1] * 1000:.1f} mm fast (and is remembered)"))

# learns: a toy life in which only caution lowers the body's future drive. Recorded as a life is (cw_think_life5):
# each step's input carries the acts in force before it, the acts it decided, and the drive so far
rng = np.random.default_rng(0); segs = []
for life in range(48):
    T_ = 320; x = rng.normal(0, 1, (T_, M3.NX3)).astype(np.float32) * 0.3
    acts = np.zeros((T_, 6), np.int64); dec = np.zeros(T_, np.float32); xm = np.zeros(T_, np.int64)
    D = np.zeros(T_, np.float32); d_ = 0.4; cur = np.asarray(M4.DEFAULT_ACTS).copy()
    for t in range(T_):
        x[t, 19:33] = M4.acts_onehot(cur[None])[0]; x[t, -2] = 0.0; x[t, -1] = t / M4.LIFE; D[t] = d_
        if t % 10 == 0:                                   # a decision: each act an experiment with chance 1/2
            cur = np.asarray(M4.DEFAULT_ACTS).copy(); r = (rng.uniform(size=6) < 0.5) & (np.arange(6) != 4)
            cur[r] = rng.integers(0, 1 << 30, 6)[r] % np.asarray(M4.NOPT)[r]
            dec[t] = 1; xm[t] = int(sum(int(b) << j for j, b in enumerate(r)))
        acts[t] = cur
        d_ = float(np.clip(d_ + 0.001 - 0.006 * (cur[1] == 2) + rng.normal(0, 0.002), 0, 1))
    segs.append(dict(x=x, a=acts, D=D, wi=np.zeros(T_, np.float32), dec=dec, ev=np.zeros(T_, np.int64), xm=xm, dead=False))
torch.manual_seed(0)
aff = M4.Affect(nx=M3.NX3, nc=1, heads=5)
M4.train_affect(aff, segs, "cpu", steps=400, L=32, burn=8, batch=32, lr=3e-3, log=lambda *a: None, boot=True)
h, zs = aff.init_state(16, "cpu")
with torch.no_grad():                                         # 16 robots feel 40 steps of their own lives
    for t in range(40):
        h, zs, z = aff.cell(torch.as_tensor(np.stack([segs[i]["x"][t] for i in range(16)])), h, zs)
ch = M4.choose_acts(aff, z, np.full(16, float(M4.LIFE)), np.random.default_rng(0), beta0=0.0, eps0=0.0, eps1=0.0,
                    c=torch.zeros(16, 1), safe=2.0)
others = np.delete(ch, 1, axis=1); dflt = np.delete(np.asarray(M4.DEFAULT_ACTS), 1)
res.append(ok((ch[:, 1] == 2).mean() >= 0.9 and (others == dflt).mean() >= 0.95,
              f"learns: from 48 toy lives where only caution lowers the body's future drive, it chooses caution for "
              f"{(ch[:, 1] == 2).mean():.0%} of 16 robots and keeps the habit for {(others == dflt).mean():.0%} of the other acts"))

# hold: a heavy block (the hand sags 12 mm a step under it) lifts, as vigor grows; carried, it sinks unless its
# weight is felt and held
near = {}
for hi in (0.0, 0.3):
    m_ = TK.Thinker(None, None, mem, 1, imagine_on=False, hold_i=hi)
    w_ = Pinch(1, [0.0, 0.0, 0.0325], sag=0.012); m_.reset(w_.ob(AIR, NOFIX)); last = []; best = np.inf
    for t in range(250):
        w_.step(m_.act(w_.ob(AIR, NOFIX))); d = float(np.linalg.norm(w_.blk[0, 3:6].numpy() - AIR[0, 3:6]))
        best = min(best, d); last.append(d)
    near[hi] = (best, float(np.mean(last[-100:])), float(m_.load[0]))
res.append(ok(near[0.0][0] < 0.02 and near[0.3][1] < 0.01 and near[0.0][1] > 0.03,
              f"hold: a block the hand sags 12 mm a step under reaches its goal ({near[0.0][0] * 100:.1f} cm) but, carried "
              f"by MU-3 v8, ends {near[0.0][1] * 100:.1f} cm away on average over the last 100 steps; with its weight "
              f"felt and held, {near[0.3][1] * 100:.1f} cm (a lead of {near[0.3][2] * 1000:.0f} mm)"))


# life: the whole pipeline on a fake simulator
import tempfile                                                                 # noqa: E402
from step1.external.cw_objects import layout, objects                          # noqa: E402
import cw_think_life5 as L                                                     # noqa: E402
ROBOT_K = ["time_left_for_task", "joint_positions", "joint_velocities", "end_effector_positions"]
STAGE_K = [f"tool_block_{f}" for f in ("size", "cartesian_position", "orientation", "linear_velocity", "angular_velocity")] \
    + [f"goal_block_{f}" for f in ("size", "cartesian_position", "orientation")]


class FakePool:
    """CWPool's interface over the toy world: a block to hold in the air."""
    def __init__(self, E):
        self.E = E; self.lay = layout(ROBOT_K, STAGE_K); self.w = None

    def __len__(self):
        return self.E

    def _obs(self):
        g = AIR[0]; b = self.w.blk.numpy()
        return np.concatenate([np.zeros((self.E, 19), np.float32), self.w.tips.numpy().reshape(self.E, 9), b,
                               np.repeat(g[None], self.E, 0)], 1).astype(np.float32)

    def protocol(self, task, names, seeds):
        self.w = Pinch(self.E, [0.0, 0.0, 0.0325], sag=0.004); return self._obs()

    def step(self, A, sense=False):
        self.w.step(A); O = self._obs()
        d = np.linalg.norm(self.w.blk[:, 3:6].numpy() - AIR[0, 3:6], axis=-1)
        info = [{"fractional_success": float(max(0.0, 1 - x / 0.05))} for x in d]
        return O, np.zeros(self.E), np.zeros(self.E, bool), info, toy_sense(self.w)

    def intervene_subset(self, idx, dicts):
        return np.ones(len(idx), bool), None


class _A:
    hold_i, tilt_grip = 0.3, 0


E_ = 4; rng_l = np.random.default_rng(0); torch.manual_seed(0)
pools = {t: FakePool(E_) for t in ("toyA", "toyB")}
bps = {t: M4.BodyParams(**{**L.BODY, "k_f": 0.01}) for t in pools}
bodies = {t: M4.Body(E_, bps[t]) for t in pools}; recs = {t: M4.LifeRecorder(E_) for t in pools}
aff = M4.Affect(nx=M3.NX3, nc=1, eff_kc=L.BODY["k_c"]); care = M4.Caregiver(rng=rng_l, guide_ok=False)
carry = {t: None for t in pools}; logs = []; z_sum, z_n = 0.0, 0
for r in range(2):
    stats = {}
    for t, pool in pools.items():
        mind_l = M3.Mind3(None, None, mem, E_, affect=aff, explore=True, safe=None, seed=r, imagine_on=False, hold_i=0.3)
        if carry[t] is not None:
            mind_l.h, mind_l.zs, mind_l.zv = carry[t]
        F_, st_ = L.live(pool, pool.lay, t, mind_l, bodies[t], recs[t], care, rng_l, ["P10"] * E_, list(range(E_)), 60,
                         shift_p=0.5, away_p=0.3, log=logs.append)
        stats[t] = st_; mind_l.new_life(np.nonzero(bodies[t].between_episodes())[0])
        carry[t] = (mind_l.h, mind_l.zs, mind_l.zv); z_sum = z_sum + mind_l.z_sum.numpy(); z_n += mind_l.z_n
    if r == 0:
        L.calibrate(stats, bps, logs.append)
    segs_l = [sg for t in pools for sg in recs[t].segments()]
    M4.train_affect(aff, segs_l, "cpu", steps=30, L=16, burn=4, batch=8, log=logs.append)
pooled = L.committee(aff, segs_l, "cpu", k=2, steps=20, log=logs.append)
tmp = tempfile.mkdtemp()
L.save_mind(os.path.join(tmp, "mind3.pt"), aff, pooled, z_sum / max(z_n, 1), bps, _A())
L.save_lives(os.path.join(tmp, "lives.npz"), segs_l)
ck = torch.load(os.path.join(tmp, "mind3.pt"), weights_only=False); aff_t = M3.load_affect3(ck, "cpu")
pool = FakePool(E_); O_ = pool.protocol("toyA", None, None); ob = objects(O_, pool.lay)
tm = M3.Mind3(None, None, mem, E_, affect=aff_t, explore=False, safe=2.0, imagine_on=False, hold_i=ck["hold_i"],
              lesion=None, z_ref=ck["z_ref"])
tb = M3.TestBody(E_, M4.BodyParams(**ck["body_task"]["toyA"])); tb.standard(); tm.reset(ob)
for t in range(60):
    A_ = tm.act(ob, tb.state(), tb.age); O2_, _, _, I_, sn = pool.step(A_, sense=True); ob2 = objects(O2_, pool.lay)
    fs_ = np.array([i_["fractional_success"] for i_ in I_], np.float32)
    felt_ = tb.step(M3.tip_obs(ob["tips"]), A_, M3.tip_obs(ob2["tips"]), sn, fs_, tm.think_now, call=tm.call)
    tm.observe(ob, A_, ob2, felt=felt_, sense=sn); ob = ob2
n_rec = sum(len(sg["D"]) for sg in segs_l)
res.append(ok(n_rec == 2 * 2 * 60 * E_ and aff_t.heads == 10 and aff_t.fitted
              and all(np.isfinite(bps[t].k_f) and bps[t].k_f > 0 for t in bps) and np.isfinite(fs_).all()
              and ck["affect_nx"] == M3.NX3 and len(ck["z_ref"]) == 8,
              f"life: 2 tasks x 2 rounds x {E_} robots lived ({n_rec} steps recorded, "
              f"{sum(s_['deaths'] for s_ in stats.values())} deaths in the last round, care {stats['toyA']['care']}, "
              f"food calibrated to {[round(bps[t].k_f, 4) for t in bps]}); emotion fitted, pooled into "
              f"{aff_t.heads} heads, saved, loaded and tested (last fractional success {fs_.mean():.2f})"))

print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)
