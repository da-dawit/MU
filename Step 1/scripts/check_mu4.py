"""Unit checks for MU v4 (ADR-E53; math/17), seconds on a CPU: PYTHONPATH=. python scripts/check_mu4.py

Each check is a claim of the design, tested on synthetic data:
  body       drains with effort and thinking, food restores, wear weakens a finger, death, the invulnerable control
  affect     learns to forecast the body: a cue that predicts a later drop in energy moves the forecast before it comes
  acts       the use of a mental act is learned: thinking hard is chosen where it pays and not where it only costs
  memory     one-shot (a first touch is believed), averaging, a change relearned at once when doubt is high
  caregiver  learns which care relieves, and weans (care stops as its cost rises with age); never answers if told
  imagine    per-robot planning at its own depth, the grip floor, the body's value of plans (shapes and accounting)
  mind       act + observe end to end, touch events into memory, affect inputs of the right size
"""
from __future__ import annotations

import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import cw_mu2 as M                                         # noqa: E402
from step1.external import cw_mu4 as M4                                        # noqa: E402
from step1.external.cw_mu import TIP, CPOS, CSIZE, CQ, GPOS, GQ, dyn_state     # noqa: E402

torch.manual_seed(0); rng = np.random.default_rng(0); dev = torch.device("cpu")
ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
results = []


def obs(E, lift=0.0):
    O = np.zeros((E, 56), np.float32)
    O[:, CSIZE] = 0.065; O[:, CPOS] = [0.0, 0.0, 0.0325 + lift]; O[:, CQ] = [0, 0, 0, 1]
    O[:, TIP] = np.tile([0.04, 0.0, 0.03, -0.02, 0.035, 0.03, -0.02, -0.035, 0.03], (E, 1))
    O[:, GPOS] = [0.05, 0.05, 0.0325]; O[:, GQ] = [0, 0, 0, 1]
    return O


# ---------------------------------------------------------------- body
p = M4.BodyParams(); E = 4; b = M4.Body(E, p); O = obs(E); A = O[:, TIP].copy(); A[:, 0] += 0.01
sense = {"torques": np.zeros((E, 9), np.float32), "tip_force": np.zeros((E, 3), np.float32),
         "tip_force_cube": np.zeros((E, 3), np.float32)}
sense["torques"][1] = 0.3; e0 = b.e.copy()
f = b.step(O, A, O, sense, fs=np.array([0, 0, 1, 0], np.float32), think=np.array([0, 0, 0, 3], np.float32))
results.append(ok(f["de"][1] < f["de"][0] < 0 and f["de"][2] > 0 and f["de"][3] < f["de"][0],
                  f"body: effort and thinking drain, food restores (de {np.round(f['de'] * 1000, 2)} x1e-3)"))
b.w[0, 0] = 1.0; X = b.execute(O, O[:, TIP] + 0.01)
results.append(ok(np.allclose(X[0, :3] - O[0, TIP][:3], 0.005) and np.allclose(X[0, 3:6] - O[0, TIP][3:6], 0.01),
                  "body: a fully worn finger moves half as far (pain as lost capacity)"))
b.w[0, 0] = 0.999; sense["tip_force"][0, 0] = 50.0
f = b.step(O, A, O, sense, fs=np.zeros(E, np.float32), think=np.zeros(E, np.float32))
results.append(ok(f["died"][0] and not b.alive[0] and b.D()[0] == 1.0, "body: death at full wear, drive 1"))
dead = b.between_episodes()
results.append(ok(dead[0] and b.alive[0] and b.age[0] == 0 and b.e[0] == p.e_born, "body: a newborn takes the dead slot"))
bi = M4.Body(E, p, invulnerable=True); f = bi.step(O, A, O, sense, fs=np.zeros(E, np.float32), think=np.ones(E, np.float32) * 9)
results.append(ok(np.all(f["de"] == 0) and np.all(bi.w == 0), "body: the invulnerable control loses nothing"))

# ---------------------------------------------------------------- affect: forecasting the body
def synth_lives(n_lives=48, T=320, cue_effect=True, act_effect=False):
    segs = []
    for _ in range(n_lives):
        x = np.zeros((T, M4.NX), np.float32); a = np.tile(np.asarray(M4.DEFAULT_ACTS), (T, 1)); e = 0.8; D = []
        dec = np.zeros(T, np.float32); de_prev = 0.0
        cue_t = rng.integers(40, 200) if (cue_effect and rng.uniform() < 0.7) else 10_000
        ctx = rng.integers(0, 2)
        for t in range(T):
            if act_effect and t % 10 == 0:
                a[t:t + 10, 0] = rng.integers(0, 3); dec[t] = 1.0
            de = -0.0005 + 0.01 * (0.6 - e)                                           # a homeostatic pull to 0.6
            if t >= cue_t + 30:
                de -= 0.004                                                       # a hidden danger arrives 30 steps later
            if act_effect:
                th = a[t, 0]
                de += (0.003 * th if ctx == 1 else 0.0) - 0.0015 * th             # thinking pays in context 1 only
            x[t, 0] = e; x[t, 10] = de_prev * 100                                   # what the body felt so far
            e = float(np.clip(e + de, 0, 1)); D.append(0.5 * (1 - e) ** 2); de_prev = de
            x[t, 12] = 1.0 if t == cue_t else 0.0                                 # the cue (a surprise input)
            x[t, 14] = ctx                                                        # the context, seen
        segs.append(dict(x=x, a=a, D=np.asarray(D, np.float32), wi=np.zeros(T, np.float32), dec=dec, dead=False))
    return segs


aff = M4.Affect(); segs = synth_lives(n_lives=160)                                 # anticipation needs ~160 lives
l0 = M4.train_affect(aff, segs, dev, steps=20, L=48, burn=8, batch=64, log=lambda *x: None)
l1 = M4.train_affect(aff, segs, dev, steps=1480, L=48, burn=8, batch=64, log=lambda *x: None)   # the life's budget:
results.append(ok(l1 < l0 * 0.8, f"affect: learns to forecast the body (loss {l0:.4f} -> {l1:.4f})"))   # at 500 steps a
diffs = []                                                        # delayed cue is learned all or not at all (OBS 5.124)
with torch.no_grad():                                                            # after a cue, the 50-step forecast rises
    for s in [s for s in segs if s["x"][:, 12].any()][:40]:
        cue = int(np.nonzero(s["x"][:, 12])[0][0]); h, zs = aff.init_state(1, dev); preds = []
        for t in range(cue + 10):
            h, zs, z = aff.cell(torch.as_tensor(s["x"][t:t + 1]), h, zs)
            preds.append(float(aff.predict(z, torch.as_tensor(s["a"][t:t + 1]), torch.zeros(1)).mean(0)[0, 2]))
        diffs.append(preds[cue + 5] - preds[cue - 2])
diffs = np.array(diffs)
results.append(ok((diffs > 0.002).mean() >= 0.8, f"affect: a cue of danger raises the 50-step forecast before the danger "
                  f"(in {(diffs > 0.002).mean():.0%} of {len(diffs)} lives; mean rise {diffs.mean():+.4f})"))

# ---------------------------------------------------------------- acts: the use of thinking is learned
aff2 = M4.Affect(); segs2 = synth_lives(n_lives=96, act_effect=True, cue_effect=False)
M4.train_affect(aff2, segs2, dev, steps=1200, L=48, burn=8, batch=64, lr=3e-3, log=lambda *x: None)
held_out = synth_lives(n_lives=32, act_effect=True, cue_effect=False)            # fresh lives, real decision moments
with torch.no_grad():
    picks = {0: np.zeros(3, int), 1: np.zeros(3, int)}
    for sg in held_out:
        ctx = int(sg["x"][0, 14]); h, zs = aff2.init_state(1, dev)
        for t in range(len(sg["D"])):
            h, zs, z = aff2.cell(torch.as_tensor(sg["x"][t:t + 1]), h, zs)
            if sg["dec"][t]:
                a = M4.choose_acts(aff2, z, age=np.full(1, 1e6), rng=np.random.default_rng(1), eps0=0, eps1=0)
                picks[ctx][a[0, 0]] += 1
results.append(ok(picks[1][2] > 0.6 * picks[1].sum() and picks[0][0] > 0.6 * picks[0].sum(),
                  f"acts: thinking hard is chosen where it pays (context 1: {picks[1]}) and not where it only costs "
                  f"(context 0: {picks[0]})"))

# ---------------------------------------------------------------- memory
mem = M4.TouchMemory(dk=5, radius=0.5)
k = mem.kind_of(np.zeros((1, 5), np.float32))[0]
mem.write(k, 0.008, dropped=False, held=True)
results.append(ok(abs(mem.recall(np.array([k]))[1][0] - 0.008) < 0.0015, f"memory: a first touch is believed "
                  f"(grip {mem.recall(np.array([k]))[1][0] * 1000:.1f} mm)"))
for _ in range(10):
    mem.write(k, 0.008 + rng.normal(0, 0.0005), dropped=False, held=True)
g_before = mem.recall(np.array([k]))[1][0]
m_hi = M4.TouchMemory(dk=5, radius=0.5); m_lo = M4.TouchMemory(dk=5, radius=0.5)
for mm in (m_hi, m_lo):
    kk = mm.kind_of(np.zeros((1, 5), np.float32))[0]
    for _ in range(10):
        mm.write(kk, 0.008, dropped=False, held=True, hazard=0.05)
m_hi.write(0, 0.014, dropped=False, held=True, hazard=0.6); m_lo.write(0, 0.014, dropped=False, held=True, hazard=0.001)
gh, gl = m_hi.recall(np.array([0]))[1][0], m_lo.recall(np.array([0]))[1][0]
results.append(ok(gh > gl + 0.001, f"memory: with doubt high, a changed grip is relearned at once ({gh * 1000:.1f} mm) "
                  f"against {gl * 1000:.1f} mm with doubt low"))
pd0 = mem.recall(np.array([k]))[0][0]; mem.write(k, 0.004, dropped=True, held=False, salience=1.0)
results.append(ok(mem.recall(np.array([k]))[0][0] > pd0 + 0.05, "memory: one drop raises the chance of a drop"))
results.append(ok(mem.kind_of(np.ones((1, 5), np.float32) * 3)[0] != k, "memory: a different feel is a new kind"))

# ---------------------------------------------------------------- caregiver
cg = M4.Caregiver(eps=0.0, rng=np.random.default_rng(0))
for _ in range(50):
    cg.learn(np.array([1]), np.array([1000.0]), np.array([0.08]))               # feeding relieves a hungry infant
young = cg.respond(np.array([True]), np.array([1000.0]))[0]
old = cg.respond(np.array([True]), np.array([200_000.0]))[0]
results.append(ok(young == 1 and old == 0, f"caregiver: feeds a calling infant (care {young}), weans an adult (care {old})"))
results.append(ok(M4.Caregiver(never=True).respond(np.array([True, True]), np.zeros(2)).sum() == 0,
                  "caregiver: the never-answering control never answers"))
pw = 0.3                                                                           # a weaning caregiver feeds 3 calls in 10
z2 = np.zeros(2, np.float32); s0 = {k: np.zeros((2,) + v.shape[1:], np.float32) for k, v in sense.items()}
Ds = {}
for case in ("silent", "fed", "unfed"):                                           # math/17 §4: honest calls
    hb = M4.Body(2, p); hb.e[:] = [0.3, 0.85]
    fed = (M4.Caregiver().feed_amt * (1 - hb.e)).astype(np.float32) if case == "fed" else None
    Ds[case] = hb.step(O[:2], O[:2, TIP], O[:2], s0, z2, z2, call=np.full(2, case != "silent"), fed=fed)["D1"]
gain = Ds["silent"] - (pw * Ds["fed"] + (1 - pw) * Ds["unfed"])                  # expected drive a call removes
results.append(ok(gain[0] > 0 > gain[1], f"caregiver: with 3 calls in 10 fed, a call pays the needy (dD {-gain[0]:+.4f}) "
                  f"and costs the sated (dD {-gain[1]:+.4f}): weaning makes calls honest"))
cg2 = M4.Caregiver(eps=0.5, rng=np.random.default_rng(3))
care = np.array([cg2.respond(np.array([True]), np.array([1400.0]))[0] for _ in range(1000)])
results.append(ok((care[:50] > 0).mean() > 0.2 and (care[-200:] > 0).mean() < 0.05,
                  f"caregiver: chance care fades as it comes to know a grown child ({(care[:50] > 0).mean():.2f} -> "
                  f"{(care[-200:] > 0).mean():.2f})"))

# ---------------------------------------------------------------- imagination and the mind (tiny model, CPU)
m = M.BodyWorld(dz=M.DZ, split=True, world_h=64, world_layers=2)
bs = M4.BodySense(h=32)
mind = M4.Mind4(m, dev, 6, affect=M4.Affect(), bodysense=bs, memory=M4.TouchMemory(dk=5),
                doubt=M4.Doubt(64 + 8), synergy="grip", H=6, N=32, iters=2, elite=8, aim="grasp_low",
                approach_first=True, caution=0.0, feel_lr=0.01, feel_gain=0.0, k_plan=3)
M4.THINK[:] = [(8, 1, 4), (32, 2, 8), (64, 2, 16)]                               # tiny tiers for the CPU check
O = obs(6); body = np.tile([0.5, 0, 0, 0], (6, 1)).astype(np.float32)
mind.acts[:] = M4.DEFAULT_ACTS; mind.t = 1
mind.acts[0, 0] = 0; mind.acts[1, 0] = 2; mind.acts[2, 3] = 1; mind.acts[4, 4] = 1
T = mind.act(O, body=body, age=np.zeros(6), touching=np.ones(6, bool))
results.append(ok(not mind.call.any(), "mind: a call is one bit at a decision, not a cry held between decisions"))
results.append(ok(T.shape == (6, 9) and mind.think[0] < mind.think[3] < mind.think[1],
                  f"imagine: each robot imagines at its own depth (think {np.round(mind.think, 4)})"))
results.append(ok(float(mind.last_p[2, 4]) >= mind.d_hold - 1e-6, f"imagine: hold keeps a full grip "
                  f"({float(mind.last_p[2, 4]) * 1000:.1f} mm >= {mind.d_hold * 1000:.0f})"))
sense = {"torques": np.zeros((6, 9), np.float32), "tip_force": np.ones((6, 3), np.float32),
         "tip_force_cube": np.ones((6, 3), np.float32)}
b6 = M4.Body(6, p); key = np.zeros((6, 5), np.float32)
for t in range(14):                                                              # grasp, lift 3 cm, let go, fall
    lift = 0.03 if 3 <= t < 8 else 0.0
    sense["tip_force_cube"][:] = 1.0 if t < 7 else 0.0
    O2 = obs(6, lift=lift); A = mind.act(O, body=b6.state(), age=b6.age, touching=(sense["tip_force_cube"] > 0.2).sum(1) >= 2)
    felt = b6.step(O, A, O2, sense, fs=np.zeros(6, np.float32), think=mind.think)
    x = mind.observe(O, A, O2, felt=felt, sense=sense, mem_key=key); O = O2
results.append(ok(x.shape == (6, M4.NX) and mind.memory.events >= 6 and mind.memory.pdrop[0] > 0.5,
                  f"mind: act and observe run; touches reach memory ({mind.memory.events} events, p_drop "
                  f"{mind.memory.pdrop[0]:.2f}); affect input {x.shape}"))
u = mind.unsettled
results.append(ok(np.isfinite(u).all() and (u >= 0).all() and (u <= 1).all() and
                  np.allclose(x[:, M4.X_UNSETTLED], np.clip(u * 10, 0, 5)),
                  f"mind: it feels how unsettled its plan still is ({np.round(u, 3)}), and emotion hears it"))
mind_g = M4.Mind4(m, dev, 6, affect=M4.Affect(), bodysense=bs, memory=M4.TouchMemory(dk=5), doubt=M4.Doubt(64 + 8),
                  synergy="grip", H=6, N=32, iters=2, elite=8, aim="grasp_low", approach_first=True, caution=0.0,
                  feel_lr=0.01, feel_gain=0.0, k_plan=3)
O = obs(6); b6 = M4.Body(6, p); drops = 0
for t in range(14):                                                              # the same touches, in a guiding hand
    lift = 0.03 if 3 <= t < 8 else 0.0
    sense["tip_force_cube"][:] = 1.0 if t < 7 else 0.0
    O2 = obs(6, lift=lift); A = mind_g.act(O, body=b6.state(), age=b6.age, touching=(sense["tip_force_cube"] > 0.2).sum(1) >= 2)
    felt = b6.step(O, A, O2, sense, fs=np.zeros(6, np.float32), think=mind_g.think)
    mind_g.guided_now = np.ones(6, bool)
    mind_g.observe(O, A, O2, felt=felt, sense=sense, mem_key=key); O = O2; drops += int(mind_g.dropped_now.sum())
results.append(ok(mind_g.memory.events == 0 and drops > 0, f"memory: a touch held by a guiding hand teaches no grip "
                  f"({mind_g.memory.events} records), though its drop is still felt ({drops})"))
rr = M4.LifeRecorder(1)
for t in range(6):
    rr.add(np.zeros((1, M4.NX), np.float32), np.zeros((1, 6), np.int64), np.zeros(1), np.zeros(1), np.ones(1, bool),
           np.zeros(1))
rr.mark_back(0, 4, 2)
results.append(ok(rr.cur[0]["ev"] == [0, 0, 2, 0, 0, 0], "recorder: a drop is dated back to when the touch ended"))
real_choose, mind.affect.fitted = M4.choose_acts, True
M4.choose_acts = lambda *x, **k: np.ones((6, 6), np.int64)                         # every factor's second option
mind.explore = False
try:
    s0 = M._T(dyn_state(obs(6)), dev); gp = M._T(obs(6)[:, GPOS], dev)
    mind._decide(s0, gp, np.full(6, 1e6))
    coherent = (mind.acts[:, 3] == 1).all() and (mind.acts[:, 5] == 0).all()
finally:
    M4.choose_acts = real_choose
results.append(ok(coherent, "mind: a hold does not let go in the same breath"))
# experiments (OBS 5.137): an act's effect is counted only where that act was drawn at random
affx = M4.Affect(); zx = torch.randn(4, 8); ax = torch.as_tensor(np.tile([2, 0, 1, 1, 0, 0], (4, 1)))
only_think = torch.zeros(4, 6); only_think[:, 0] = 1
with torch.no_grad():
    g0x, gjx = affx.contrib(zx)
    g = gjx[0] - gjx[0].mean(-2, keepdim=True)
    manual = g0x + g[:, torch.arange(4), 2]                                       # baseline + the think term alone
    got = affx.predict(zx, ax, only_think)
results.append(ok(torch.allclose(got, manual, atol=1e-6), "affect: an act's effect counts only where it was an experiment"))
mind.affect.fitted = True; mind.explore = True; mind.q_exp = 0.1
s0 = M._T(dyn_state(obs(6)), dev); gp = M._T(obs(6)[:, GPOS], dev); flags = []
for _ in range(60):
    mind._decide(s0, gp, np.full(6, 1e6)); flags.append(mind.exp.mean())
mind.explore = False; mind._decide(s0, gp, np.full(6, 1e6))
results.append(ok(0.06 < np.mean(flags) < 0.14 and not mind.exp.any(),
                  f"mind: in life {np.mean(flags):.0%} of acts are experiments, at test none"))

# ---------------------------------------------------------------- the act values' context (OBS 5.142)
old_c = M4.Affect(); new_c = M4.with_context(old_c, 1)
with torch.no_grad():
    zc = torch.randn(8, 8); ac = torch.as_tensor(rng.integers(0, 2, (8, 6)))
    same = all(torch.allclose(new_c.predict(zc, ac, c=torch.full((8, 1), v)), old_c.predict(zc, ac), atol=1e-6)
               for v in (0.0, 1.0))
results.append(ok(same and new_c.nc == 1, "affect: heads given a context start exactly where they were"))


def call_lives(n_lives=64, T=320):
    """A call is answered with a meal (half the hunger) only when someone is there; it always costs 0.03."""
    segs = []
    for i in range(n_lives):
        x = np.zeros((T, M4.NX), np.float32); a = np.tile(np.asarray(M4.DEFAULT_ACTS), (T, 1)); D = []
        dec = np.zeros(T, np.float32); xm = np.zeros(T, np.int64); there = i % 2; e = rng.uniform(0.2, 0.9)
        for t in range(T):
            if t % 10 == 0 and rng.uniform() < 0.3:
                e = rng.uniform(0.1, 0.9)                         # the world moves the body about (every need is met)
            de = 0.002 * (0.55 - e)
            if t % 10 == 0:
                dec[t] = 1.0; a[t:t + 10, 4] = rng.integers(0, 2); xm[t] = 1 << 4      # every call an experiment
                if a[t, 4] == 1:
                    de += (0.5 * (1 - e) if there else 0.0) - 0.03
            x[t, 0] = e; x[t, M4.X_PRESENT] = there
            e = float(np.clip(e + de, 0, 1)); D.append(0.5 * (1 - e) ** 2)
        segs.append(dict(x=x, a=a, D=np.asarray(D, np.float32), wi=np.zeros(T, np.float32), dec=dec,
                         ev=np.zeros(T, np.int64), xm=xm, dead=False))
    return segs


aff_c = M4.Affect(nc=1)
M4.train_affect(aff_c, call_lives(), dev, steps=600, L=48, burn=8, batch=64, lr=3e-3, log=lambda *x: None,
                heads_only=True)
calls = {(1, True): [], (0, True): [], (0, False): []}
with torch.no_grad():
    for sg in call_lives(n_lives=24):
        there = int(sg["x"][0, M4.X_PRESENT]); h, zs = aff_c.init_state(1, dev)
        for t in range(len(sg["D"])):
            h, zs, z = aff_c.cell(torch.as_tensor(sg["x"][t:t + 1]), h, zs)
            if sg["dec"][t] and (there, sg["x"][t, 0] < 0.5) in calls:
                a = M4.choose_acts(aff_c, z, age=np.full(1, 1e6), rng=np.random.default_rng(1), eps0=0, eps1=0,
                                   c=torch.full((1, 1), float(there)))
                calls[(there, sg["x"][t, 0] < 0.5)].append(a[0, 4])
r_c = {k: float(np.mean(v)) if v else float("nan") for k, v in calls.items()}
results.append(ok(r_c[(1, True)] > 0.7 and r_c[(0, True)] < 0.3 and r_c[(0, False)] < 0.2,
                  f"affect: a refit of the heads learns that a call is worth something only when someone is there "
                  f"(calls: hungry with someone {r_c[(1, True)]:.2f}, hungry alone {r_c[(0, True)]:.2f}, "
                  f"sated alone {r_c[(0, False)]:.2f})"))

# bootstrapped heads (OBS 5.142): identical heads stay identical on shared batches, and part on their own resamples
def twin_heads():
    a_ = M4.Affect(nc=1); a_.fitted = True
    for k in range(1, a_.heads):
        a_.g0[k].load_state_dict(a_.g0[0].state_dict())
        for j in range(len(M4.NOPT)):
            a_.gj[k][j].load_state_dict(a_.gj[0][j].state_dict())
    return a_


spread = {}
for boot in (False, True):
    a_ = twin_heads()
    M4.train_affect(a_, call_lives(n_lives=16), dev, steps=30, L=32, burn=8, batch=32, log=lambda *x: None,
                    heads_only=True, boot=boot)
    with torch.no_grad():
        spread[boot] = float(a_.predict(torch.randn(16, 8), torch.zeros(16, 6, dtype=torch.long),
                                        c=torch.ones(16, 1)).std(0).mean())
results.append(ok(spread[False] < 1e-6 < spread[True],
                  f"affect: identical heads stay identical on shared batches ({spread[False]:.1e}) and part on their own "
                  f"resamples ({spread[True]:.1e})"))

# the face grip (OBS 5.143): an off-centre fingertip goes to its face's centre, along the normal; the radial one does not
st_ = torch.zeros(1, M4.NS); st_[0, M4.D_CQ] = torch.tensor([0.0, 0.0, 0.0, 1.0]); st_[0, M4.D_SIZE] = 0.065
tips_ = torch.tensor([[0.045, 0.02, 0.0, -0.02, 0.045, 0.0, -0.045, -0.01, 0.0]]); st_[0, M4.D_TIP] = tips_
pp = torch.zeros(1, 14); pp[0, 4] = 0.012                                          # a 12 mm grip, nothing else
end_face = (tips_ + M.synergy_moves(st_, pp, "face", 1.0)).view(3, 3)
end_rad = (tips_ + M.synergy_moves(st_, pp, True, 1.0)).view(3, 3)
want = torch.tensor([[0.0205, 0.0, 0.0], [0.0, 0.0205, 0.0], [-0.0205, 0.0, 0.0]])
results.append(ok(torch.allclose(end_face, want, atol=1e-6) and not torch.allclose(end_rad, want, atol=1e-3),
                  "imagine: the face grip centres each fingertip on its face, 12 mm in along the normal; the radial one "
                  f"does not (radial ends {end_rad[0, :2].numpy().round(4)} for the first fingertip)"))

# the exact call cost (OBS 5.145): a call that the heads believe helps a little loses to its certain cost
aff_e = M4.Affect(nc=1)
with torch.no_grad():
    g0e, gje = aff_e.contrib(torch.zeros(4, 8))
fake = [torch.zeros_like(g) for g in gje]
fake[4][..., 1, :] = -0.004                                                        # "calling lowers drive by 0.004"
aff_e.contrib = lambda z, c=None: (g0e, fake)
e4 = np.array([0.2, 0.5, 0.7, 0.95])
a_off = M4.choose_acts(aff_e, torch.zeros(4, 8), age=np.full(4, 1e6), rng=np.random.default_rng(0), beta0=0.0,
                       eps0=0, eps1=0)
aff_e.eff_kc = 0.03
a_on = M4.choose_acts(aff_e, torch.zeros(4, 8), age=np.full(4, 1e6), rng=np.random.default_rng(0), beta0=0.0,
                      eps0=0, eps1=0, e=e4)
results.append(ok((a_off[:, 4] == 1).all() and list(a_on[:, 4]) == [0, 0, 0, 1],
                  f"acts: a call believed to help by 0.004 is made without its exact cost {a_off[:, 4]}, and with it only "
                  f"where the cost (1 - e) 0.03 is smaller {a_on[:, 4]}"))
aff_k = M4.Affect(nc=1, eff_kc=0.03)
M4.train_affect(aff_k, call_lives(), dev, steps=600, L=48, burn=8, batch=64, lr=3e-3, log=lambda *x: None,
                heads_only=True)
calls_k = {(1, True): [], (0, True): [], (0, False): []}
with torch.no_grad():
    for sg in call_lives(n_lives=24):
        there = int(sg["x"][0, M4.X_PRESENT]); h, zs = aff_k.init_state(1, dev)
        for t in range(len(sg["D"])):
            h, zs, z = aff_k.cell(torch.as_tensor(sg["x"][t:t + 1]), h, zs)
            if sg["dec"][t] and (there, sg["x"][t, 0] < 0.5) in calls_k:
                a = M4.choose_acts(aff_k, z, age=np.full(1, 1e6), rng=np.random.default_rng(1), eps0=0, eps1=0,
                                   c=torch.full((1, 1), float(there)), e=sg["x"][t:t + 1, 0])
                calls_k[(there, sg["x"][t, 0] < 0.5)].append(a[0, 4])
r_k = {k_: float(np.mean(v)) if v else float("nan") for k_, v in calls_k.items()}
results.append(ok(r_k[(1, True)] > 0.7 and r_k[(0, True)] < 0.1 and r_k[(0, False)] < 0.1,
                  f"affect: with the call's cost exact, a refit calls when hungry with someone there "
                  f"({r_k[(1, True)]:.2f}) and not alone (hungry {r_k[(0, True)]:.2f}, sated {r_k[(0, False)]:.2f})"))

# the slip reflex (OBS 5.147): a held, lifted cube sinking against the fingertips tightens the grip; nothing else does
Oa, Ob = obs(3, lift=0.03), obs(3, lift=0.03)
Ob[0, CPOS.start + 2] -= 0.002                                                   # robot 0: the cube sinks 2 mm
Ob[1, CPOS.start + 2] -= 0.002; Ob[1, TIP] = Oa[1, TIP] - np.tile([0, 0, 0.002], 3)  # robot 1: cube and hand sink as one
ftc = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])             # robot 2 holds nothing
ex, sl = M4.slip_update(Oa, Ob, ftc, np.array([0.0, 0.0, 0.004], np.float32))
tg = M4.slip_squeeze(Oa[:, TIP], Oa, np.array([0.002, 0.0, 0.0], np.float32))
d0 = np.linalg.norm(Oa[0, TIP].reshape(3, 3)[:, :2] - Oa[0, CPOS][:2], axis=1)
d1 = np.linalg.norm(tg[0].reshape(3, 3)[:, :2] - Oa[0, CPOS][:2], axis=1)
results.append(ok(list(sl) == [True, False, False] and np.allclose(ex, [0.002, 0.0, 0.0]) and np.allclose(d0 - d1, 0.002)
                  and np.allclose(tg[1:], Oa[1:, TIP]),
                  "slip reflex: a sinking held cube tightens the grip by 2 mm, a hand sinking with it or no hold does not; "
                  "the squeeze moves each fingertip 2 mm in"))

# the committee (OBS 5.148): pooled refits keep the feeling; their mean forecast is the mean of the refits' means
base_a = M4.Affect(nc=1, eff_kc=0.03); base_a.fitted = True
ra, rb = M4.with_context(M4.Affect(), 1), M4.with_context(M4.Affect(), 1)
for r_ in (ra, rb):
    r_.load_state_dict({**r_.state_dict(), **{k: v for k, v in base_a.state_dict().items() if not k.startswith(("g0.", "gj."))}})
    r_.eff_kc = 0.03
pool_ = M4.pool_affects([ra, rb])
with torch.no_grad():
    zp, ap_, cp = torch.randn(6, 8), torch.as_tensor(rng.integers(0, 2, (6, 6))), torch.ones(6, 1)
    mean_pool = pool_.predict(zp, ap_, c=cp).mean(0)
    mean_two = (ra.predict(zp, ap_, c=cp).mean(0) + rb.predict(zp, ap_, c=cp).mean(0)) / 2
results.append(ok(pool_.heads == 10 and torch.allclose(mean_pool, mean_two, atol=1e-5)
                  and torch.equal(pool_.gru.weight_ih, ra.gru.weight_ih),
                  "committee: two refits pooled into 10 heads; its mean forecast is the mean of theirs; the feeling kept"))

# safe policy improvement (OBS 5.149): a departure better only on average stays at the default; a sure one is taken
aff_s = M4.Affect()
with torch.no_grad():
    g0s_, gjs_ = aff_s.contrib(torch.zeros(3, 8))
fk = [torch.zeros_like(g) for g in gjs_]
fk[0][:, :, 2, :] = torch.tensor([-0.05, 0.03, -0.03, 0.01, -0.01])[:, None, None]  # deep thinking: better on average, unsure
fk[1][:, :, 2, :] = torch.tensor([-0.010, -0.011, -0.009, -0.010, -0.012])[:, None, None]  # caution: better, sure
aff_s.contrib = lambda z, c=None: (g0s_, fk)
kw_ = dict(age=np.full(3, 1e6), rng=np.random.default_rng(0), beta0=0.0, eps0=0, eps1=0)
a_mean = M4.choose_acts(aff_s, torch.zeros(3, 8), **kw_)
a_safe = M4.choose_acts(aff_s, torch.zeros(3, 8), safe=1.0, **kw_)
results.append(ok((a_mean[:, 0] == 2).all() and (a_safe[:, 0] == M4.DEFAULT_ACTS[0]).all() and (a_safe[:, 1] == 2).all()
                  and (a_safe[:, 2:] == np.asarray(M4.DEFAULT_ACTS)[2:]).all(),
                  "safe acts: an unsure departure (deep thinking) stays at the default, a sure one (caution) is taken"))

# more evidence early (OBS 5.149): a newborn's acts are experiments more often, a grown mind's at q_exp
mind.affect.fitted = True; mind.explore = True; mind.q_exp = 0.1; mind.q_exp_young = 0.5
rates = {}
for age_ in (0.0, 1e6):
    fl_ = []
    for _ in range(60):
        mind._decide(s0, gp, np.full(6, age_)); fl_.append(mind.exp.mean())
    rates[age_] = float(np.mean(fl_))
mind.q_exp_young = None; mind.explore = False
results.append(ok(0.38 < rates[0.0] < 0.62 and 0.06 < rates[1e6] < 0.14,
                  f"mind: a newborn experiments with {rates[0.0]:.0%} of its acts, a grown one {rates[1e6]:.0%}"))

# ---------------------------------------------------------------- the rule competitor (OBS 5.142)
ra = M4.rule_acts(np.array([0.9, 0.3, 0.3, 0.9]), np.array([True, False, False, False]), np.array([1, 1, 0, 0]))
results.append(ok(list(ra[:, 0]) == [2, 1, 1, 2] and list(ra[:, 4]) == [0, 1, 0, 0] and list(ra[:, 3]) == [1, 0, 0, 0]
                  and (ra[:, [1, 2, 5]] == np.asarray(M4.DEFAULT_ACTS)[[1, 2, 5]]).all(),
                  "rule: deep thinking while energy allows, a call only when hungry with someone there, a hold while "
                  "touching"))
mind.rule = True; mind.e_now = np.linspace(0.1, 0.9, 6).astype(np.float32); mind.touch_now = np.zeros(6, bool)
mind.present = np.ones(6, np.float32)
mind._decide(s0, gp, np.full(6, 1e6))
results.append(ok((mind.acts == M4.rule_acts(mind.e_now, mind.touch_now, mind.present)).all() and not mind.exp.any(),
                  "mind: the rule arm acts by the rule, with no experiments"))
mind.rule = False
print(f"\n{sum(results)} of {len(results)} checks pass")
sys.exit(0 if all(results) else 1)
