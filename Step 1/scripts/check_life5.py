"""The life's per-step loop (cw_life5.live) against a fake simulator pool, seconds on a CPU (ADR-E53):
  PYTHONPATH=. python scripts/check_life5.py

Checks that a life runs and is recorded consistently: the body drains and can die (a dead slot is reborn), calls reach
the caregiver who feeds, soothes or guides (the guided hand overrides the robot's command in picking), mid-episode
shifts are sent, lives are recorded for the affect system (one sequence per life, decisions marked), the senses are
kept for the body-sense model, and the affect and body-sense models train on what was recorded.
"""
from __future__ import annotations

import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_mu2 as M                                         # noqa: E402
from step1.external import cw_mu4 as M4                                        # noqa: E402
from step1.external.cw_mu import TIP, CPOS, CSIZE, CQ, GPOS, GQ                # noqa: E402
import cw_life5 as L                                                           # noqa: E402

rng = np.random.default_rng(0); torch.manual_seed(0); dev = torch.device("cpu")
ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []


class FakePool:
    """Synthetic CausalWorld: fingertips go where commanded; the cube sits still; senses are random."""

    def __init__(self, n):
        self.n = n; self.scripted = 0; self.reset_calls = 0; self.shifts = 0

    def __len__(self):
        return self.n

    def protocol(self, bench, names, seeds):
        O = np.zeros((self.n, 56), np.float32)
        O[:, CSIZE] = 0.065; O[:, CPOS] = [0.0, 0.0, 0.0325]; O[:, CQ] = [0, 0, 0, 1]
        O[:, TIP] = np.tile([0.05, 0.0, 0.03, -0.03, 0.04, 0.03, -0.03, -0.04, 0.03], (self.n, 1))
        O[:, GPOS] = [0.05, 0.05, 0.08]; O[:, GQ] = [0, 0, 0, 1]
        self.O = O; return O.copy()

    def step(self, A, sense=False):
        O2 = self.O.copy(); O2[:, TIP] = A; self.O = O2
        I = [{"fractional_success": float(v)} for v in rng.uniform(0, 0.4, self.n)]
        S = {"torques": rng.normal(0, 0.15, (self.n, 9)).astype(np.float32),
             "tip_force": rng.uniform(0, 4, (self.n, 3)).astype(np.float32),
             "tip_force_cube": rng.uniform(0, 3, (self.n, 3)).astype(np.float32)}
        out = (O2.copy(), np.zeros(self.n), np.zeros(self.n, bool), I)
        return out + (S,) if sense else out

    def call_all(self, cmd, args):
        out = []
        for i, a in enumerate(args):
            if a == "reset":
                self.reset_calls += 1; out.append("ok")
            elif a == "act":
                self.scripted += 1; out.append(((self.O[i, TIP] + 0.001).tolist(), 2))
            elif isinstance(a, list) and cmd == "render":                     # a grey camera frame
                out.append((a[0], a[1], bytes(a[0] * a[1] * 3)))
            else:
                out.append(None)
        return out

    def intervene_subset(self, idx, dicts):
        self.shifts += len(idx); return np.ones(len(idx), bool), self.O[list(idx)]


E, T = 6, 30
m = M.BodyWorld(dz=M.DZ, split=True, world_h=64, world_layers=2)
M4.THINK[:] = [(8, 1, 4), (16, 2, 8), (32, 2, 8)]
affect, bs, doubt, mem = M4.Affect(), M4.BodySense(h=32), M4.Doubt(64 + 8), M4.TouchMemory(dk=5)
bp = M4.BodyParams(delta0=0.03)                                                  # a hard body: some will die
body = M4.Body(E, bp); rec = M4.LifeRecorder(E)
care = M4.Caregiver(eps=1.0, rng=np.random.default_rng(1))                       # answers with any kind of care
mind = M4.Mind4(m, dev, E, affect=affect, bodysense=None, memory=mem, doubt=doubt, body_p=bp, synergy="grip", H=4,
                N=16, iters=1, elite=4, aim="grasp_low", approach_first=True, caution=0.0, feel_lr=0.01, feel_gain=0.0,
                k_plan=3)
mind.rng = np.random.default_rng(3)


def always_calling(mi):
    """Calls are one bit per decision now: in these short fake lives every decision calls, so care is exercised."""
    dec = mi._decide

    def d(*x):
        dec(*x); mi.acts[:, 4] = 1
    mi._decide = d


always_calling(mind)
pool = FakePool(E)
F, exp, sen, st = L.live(pool, "picking", mind, body, rec, care, rng, ["P10"] * E, list(range(E)), T, shift_p=1.0,
                         log=lambda *x: None)
res.append(ok(F.shape == (E, T) and exp[0].shape[:2] == (E, T) and sen[2].shape == (E * T, 3),
              f"life: an episode runs (fs {F.shape}, experience {exp[0].shape}, senses {sen[2].shape})"))
res.append(ok(st["deaths"] > 0 and (~body.alive).sum() == st["deaths"], f"life: bodies die ({st['deaths']} deaths)"))
res.append(ok(pool.shifts == E, f"life: every robot's world shifted once ({pool.shifts})"))
res.append(ok(st["calls"] > 0 and st["care"][1:].sum() > 0, f"life: calls ({st['calls']}) reach the caregiver, who "
              f"cares {st['care'].tolist()} (none, feed, soothe, guide)"))
res.append(ok(st["care"][3] == 0 or (pool.reset_calls > 0 and pool.scripted > 0),
              f"life: the guided hand runs CausalWorld's program ({pool.reset_calls} starts, {pool.scripted} steps)"))
segs = rec.segments()
dead_segs = [s for s in segs if s["dead"]]
res.append(ok(len(dead_segs) == st["deaths"] and all(s["D"][-1] == 1.0 for s in dead_segs),
              f"life: each death closes a life with drive 1 ({len(dead_segs)} closed)"))
res.append(ok(all(len(s["x"]) == len(s["a"]) == len(s["D"]) == len(s["dec"]) for s in segs) and
              sum(float(s["dec"].sum()) for s in segs) > 0, "life: records aligned, decision moments marked"))
nev = {b: int(sum(((sg["ev"] & b) > 0).sum() for sg in segs)) for b in (1, 2, 4, 8)}
res.append(ok(nev[1] > 0 and nev[4] > 0 and nev[8] > 0, f"life: events recorded for the appraisal tests (shifts "
              f"{nev[1]}, first felt {nev[8]}, drops {nev[2]}, care {nev[4]})"))
reborn = body.between_episodes()
res.append(ok(reborn.sum() == st["deaths"] and body.alive.all(), f"life: {int(reborn.sum())} dead slots reborn"))
res.append(ok(all("xm" in sg and len(sg["xm"]) == len(sg["D"]) for sg in segs) and
              sum(int((sg["xm"] > 0).sum()) for sg in segs) > 0,
              f"life: the acts that were experiments are recorded ({sum(int((sg['xm'] > 0).sum()) for sg in segs)} "
              f"decisions with one)"))
loss = M4.train_affect(affect, segs, dev, steps=5, L=16, burn=4, batch=8, log=lambda *x: None)
r2 = M4.train_bodysense(bs, sen[0], sen[1], sen[2], sen[3], dev, steps=5, log=lambda *x: None)
res.append(ok(np.isfinite(loss) and torch.isfinite(r2).all(), f"life: affect (loss {loss:.3f}) and body sense train "
              f"on what was lived"))

# the caregiver's relief: in a population that drains, a meal still relieves (measured against the untended)
cg = M4.Caregiver(eps=0.0, rng=np.random.default_rng(5))
mind2 = M4.Mind4(m, dev, E, affect=M4.Affect(), memory=M4.TouchMemory(dk=5), doubt=M4.Doubt(64 + 8), body_p=bp,
                 synergy="grip", H=4, N=16, iters=1, elite=4, aim="grasp_low", approach_first=True, caution=0.0,
                 feel_lr=0.01, feel_gain=0.0, k_plan=3)
dec2 = mind2._decide


def half_calling(*x):                                    # half the children call, so some stay untended
    dec2(*x); mind2.acts[:, 4] = np.arange(E) % 2


mind2._decide = half_calling
_, _, _, st2 = L.live(FakePool(E), "pushing", mind2, M4.Body(E, M4.BodyParams(delta0=0.03)), M4.LifeRecorder(E), cg,
                      rng, ["P0"] * E, list(range(E)), T, 0.0, log=lambda *x: None)
fed_relief = cg.sum[1].sum() / max(cg.cnt[1].sum(), 1e-9)
res.append(ok(st2["care"][1] > 0 and st2["deaths"] > 0 and fed_relief > 0 and st2["care"][3] == 0 and not cg.guide_ok,
              f"caregiver: a meal relieves even children who then die ({st2['deaths']} deaths; learned relief "
              f"{fed_relief:+.4f} over {st2['care'][1]} meals), and with no hand for pushing it never guides"))

# a caregiver who is away never answers, and the child sees that no one is there
mind3 = M4.Mind4(m, dev, E, affect=M4.Affect(), memory=M4.TouchMemory(dk=5), doubt=M4.Doubt(64 + 8), body_p=bp,
                 synergy="grip", H=4, N=16, iters=1, elite=4, aim="grasp_low", approach_first=True, caution=0.0,
                 feel_lr=0.01, feel_gain=0.0, k_plan=3)
always_calling(mind3); rec3 = M4.LifeRecorder(E)
_, _, _, st3 = L.live(FakePool(E), "picking", mind3, M4.Body(E, M4.BodyParams()), rec3,
                      M4.Caregiver(eps=1.0, rng=np.random.default_rng(6)), rng, ["P0"] * E, list(range(E)), T, 0.0,
                      log=lambda *x: None, away_p=1.0)
x3 = np.concatenate([sg["x"] for sg in rec3.segments()])
res.append(ok(st3["calls"] > 0 and st3["care"].sum() == 0 and (x3[:, M4.NX - 2] == 0).all() and st3["call_alone"] > 0,
              f"caregiver away: {st3['calls']} calls, no answer, and the child's input says no one is there"))

# generation 1: a grown MU (here an untrained one) watches, answers looks, and guides with its own hand, in pushing too
MK1 = dict(synergy=True, H=4, N=16, iters=1, elite=4, aim="imagined", approach_first=True, caution=0.0, feel_lr=0.01,
           feel_gain=0.0, k_plan=3)
pm = M4.Mind4(M.BodyWorld(dz=M.DZ, split=True, world_h=64, world_layers=2), dev, E, affect=M4.Affect(),
              memory=M4.TouchMemory(dk=5), doubt=M4.Doubt(64 + 8), body_p=bp, explore=False, **MK1)
par = M4.Parent(pm, bp); n_guide = [0]; g0 = par.guide


def counted_guide(O, mask, touching=None):
    n_guide[0] += int(mask.sum()); return g0(O, mask, touching)


par.guide = counted_guide
mind1 = M4.Mind4(m, dev, E, affect=M4.Affect(), memory=M4.TouchMemory(dk=5), doubt=M4.Doubt(64 + 8), body_p=bp, **MK1)
mind1.rng = np.random.default_rng(4); always_calling(mind1)
pool1 = FakePool(E); rec1 = M4.LifeRecorder(E)
F1, _, _, st1 = L.live(pool1, "pushing", mind1, M4.Body(E, M4.BodyParams()), rec1,
                       M4.Caregiver(eps=1.0, rng=np.random.default_rng(2)), rng, ["P0"] * E, list(range(E)), T, 0.0,
                       log=lambda *x: None, parent=par)
xs = np.concatenate([sg["x"] for sg in rec1.segments()])
res.append(ok(st1["calls"] > 0 and st1["heard"] > 0 and (xs[:, M4.NX - 3] > 0).any() and (xs[:, M4.NX - 3] == 0).any(),
              f"parent: looks are answered ({st1['calls']} calls, {st1['heard']} steps heard) and silence is 0"))
res.append(ok(st1["care"][3] > 0 and n_guide[0] > 0 and pool1.scripted == 0,
              f"parent: its own hand guides in pushing ({st1['care'][3]} guides, {n_guide[0]} guided robot-steps, "
              f"{pool1.scripted} scripted)"))

# rollout videos watch a life through its per-step hook, captioning emotion's state (cw_rollouts5)
import tempfile, cw_rollouts5 as RO                                                   # noqa: E402
per = [[] for _ in range(E)]; protos = [f"P{k}" for k in range(E)]
picks = {p_: (0, None, None) for p_ in protos}
mind5 = M4.Mind4(m, dev, E, affect=M4.Affect(), memory=M4.TouchMemory(dk=5), doubt=M4.Doubt(64 + 8), body_p=bp, **MK1)
fp = FakePool(E)
F5, _, _, _ = L.live(fp, "pushing", mind5, M4.Body(E, M4.BodyParams()), M4.LifeRecorder(E), None, rng,
                     protos, list(range(E)), T, 0.0, log=lambda *x: None,
                     on_step=RO.capture(fp, "emotion", per, protos, picks, mind5.affect, 10, T))
with tempfile.TemporaryDirectory() as td:
    RO.save_gif(RO.grid([per[0], per[1]], cols=2), os.path.join(td, "x.gif")); size = os.path.getsize(os.path.join(td, "x.gif"))
res.append(ok(all(len(q) == 4 for q in per) and size > 0, f"rollouts: a frame every 10 steps and the last ({len(per[0])} "
              f"per world), captioned with emotion's state, saved as a GIF ({size} bytes)"))

# the caregiver keeps its record per scene: what it learned feeding in pushing does not decide picking (OBS 5.132)
cg8 = M4.Caregiver(eps=0.0, rng=np.random.default_rng(9))
cg8.context("pushing"); cg8.learn(np.array([1] * 30), np.zeros(30), np.full(30, -0.05))   # meals did not help there
cg8.context("picking"); pick_first = cg8.respond(np.array([True]), np.zeros(1))[0]
cg8.context("pushing"); push_now = cg8.respond(np.array([True]), np.zeros(1))[0]
res.append(ok(pick_first == 1 and push_now != 1 and set(cg8.tables) >= {"pushing", "picking"},
              f"caregiver: a record per scene (feeds in picking {pick_first == 1}, not in pushing where meals did not "
              f"help: care {push_now})"))

# an act under a guiding hand did nothing, so it teaches no act effect (OBS 5.129)
mind7 = M4.Mind4(m, dev, E, affect=M4.Affect(), memory=M4.TouchMemory(dk=5), doubt=M4.Doubt(64 + 8), body_p=bp,
                 **{**MK1, "synergy": "grip", "aim": "grasp_low"})
dec7 = mind7._decide


def half_calling7(*x):
    dec7(*x); mind7.acts[:, 4] = np.arange(E) % 2                      # odd robots call at every decision


mind7._decide = half_calling7
care7 = M4.Caregiver(rng=np.random.default_rng(8)); care7.respond = lambda call, age: np.where(call, 3, 0)  # all guided
rec7 = M4.LifeRecorder(E)
L.live(FakePool(E), "picking", mind7, M4.Body(E, M4.BodyParams()), rec7, care7, rng, ["P10"] * E, list(range(E)), T,
       0.0, log=lambda *x: None)
dec_by = np.zeros(E)
for i in range(E):
    dec_by[i] = sum(rec7.cur[i]["dec"])
res.append(ok(dec_by[1::2].sum() == 0 and dec_by[0::2].min() > 0,
              f"credit: a guided robot's decisions teach no act effect (decisions credited: guided {dec_by[1::2]}, "
              f"own hand {dec_by[0::2]})"))

# the picking handover diagnostic (cw_pick_diag5): the program's hand, then MU's, with hold forced on
import cw_pick_diag5 as PD                                                            # noqa: E402
r_ref = PD.handover(FakePool(E), "reflex", ["P10d"] * E, list(range(E)), None, M4.Body(E, M4.BodyParams()), T)
mind6 = M4.Mind4(m, dev, E, affect=M4.Affect(), memory=M4.TouchMemory(dk=5), doubt=M4.Doubt(64 + 8), body_p=bp,
                 explore=False, **{**MK1, "synergy": "grip", "aim": "grasp_low"})              # picking's own hand
PD.force(mind6, hold=True, deep=False)
r_hold = PD.handover(FakePool(E), "hold", ["P10d"] * E, list(range(E)), mind6, M4.Body(E, M4.BodyParams()), T)
res.append(ok(r_ref["handed_over"] == E and r_hold["handed_over"] == E and r_hold.get("chose_hold") == 1.0 and
              "kept" in r_hold and r_hold.get("grip_mm_after", 0) >= mind6.d_hold * 1000 - 1e-3,
              f"pick handover: all {E} handed over; with hold forced, every decision holds (grip after "
              f"{r_hold.get('grip_mm_after', float('nan')):.1f} mm)"))
# OBS 5.142: a newborn whose act values read whether someone is there lives and learns; a grown mind's heads are refit
# with that context from what it lived; the rule competitor lives through the same loop
aff_c = M4.Affect(nc=1)
loss_c = M4.train_affect(aff_c, segs, dev, steps=5, L=16, burn=4, batch=8, log=lambda *x: None)
mind_c = M4.Mind4(m, dev, E, affect=aff_c, memory=M4.TouchMemory(dk=5), doubt=M4.Doubt(64 + 8), body_p=bp, **MK1)
rec_c = M4.LifeRecorder(E)
F_c, _, _, st_c = L.live(FakePool(E), "pushing", mind_c, M4.Body(E, M4.BodyParams()), rec_c,
                         M4.Caregiver(rng=np.random.default_rng(3)), rng, ["P0"] * E, list(range(E)), T, 0.0,
                         log=lambda *x: None, away_p=0.5)
refit = M4.with_context(affect, 1)
loss_r = M4.train_affect(refit, rec_c.segments(), dev, steps=5, L=16, burn=4, batch=8, log=lambda *x: None,
                         heads_only=True)
gru_same = all(torch.equal(a_, b_) for (k_, a_), (_, b_) in zip(refit.state_dict().items(), affect.state_dict().items())
               if not k_.startswith(("g0.", "gj.")))
call_only = M4.with_context(affect, 1); before_c = {k_: v_.clone() for k_, v_ in call_only.state_dict().items()}
segs_call = [dict(sg, xm=np.where(sg["dec"] > 0, sg["xm"] | (1 << 4), sg["xm"])) for sg in rec_c.segments()]  # calls tried
M4.train_affect(call_only, segs_call, dev, steps=5, L=16, burn=4, batch=8, log=lambda *x: None, heads_only=True,
                factors=[4])
moved = [k_ for k_, v_ in call_only.state_dict().items() if not torch.equal(v_, before_c[k_])]
gru_same = gru_same and len(moved) > 0 and all(k_.startswith("gj.") and k_.split(".")[2] == "4" for k_ in moved)
mind_r = M4.Mind4(m, dev, E, affect=refit, memory=M4.TouchMemory(dk=5), doubt=M4.Doubt(64 + 8), body_p=bp, rule=True,
                  explore=False, **MK1)
F_r, _, _, st_r = L.live(FakePool(E), "pushing", mind_r, M4.Body(E, M4.BodyParams()), M4.LifeRecorder(E), None, rng,
                         ["P0"] * E, list(range(E)), T, 0.0, log=lambda *x: None)
res.append(ok(np.isfinite(loss_c) and np.isfinite(loss_r) and gru_same and np.isfinite(F_c).all()
              and np.isfinite(F_r).all() and st_r["calls"] == 0,
              f"context (OBS 5.142): a newborn reading it lives and learns (loss {loss_c:.3f}); a refit moves only the "
              f"heads (loss {loss_r:.3f}); the rule arm lives too and never calls when no one is there"))
# stacking2 seen as pushing (OBS 5.143): the block nearer the bottom goal becomes the cube, that goal the goal
from step1.external.cw_client import stack2_as_push, stack2_choose                    # noqa: E402
O2 = np.zeros((2, 84), np.float32); O2[:, :28] = 7.0
O2[:, 28:45] = np.arange(17) + 100; O2[:, 45:62] = np.arange(17) + 200; O2[:, 62:73] = np.arange(11) + 300
O2[:, 73:84] = np.arange(11) + 400
O2[:, 32:35] = [0.0, 0.0, 0.03]; O2[:, 49:52] = [0.1, 0.1, 0.03]
O2[0, 66:69] = [0.09, 0.1, 0.03]; O2[1, 66:69] = [0.01, 0.0, 0.03]               # robot 0: block 2 nearer; 1: block 1
b2 = stack2_choose(O2); V2 = stack2_as_push(O2, b2)
res.append(ok(list(b2) == [1, 0] and V2.shape == (2, 56) and (V2[:, :28] == 7).all()
              and np.allclose(V2[0, 28:45], O2[0, 45:62]) and np.allclose(V2[1, 28:45], O2[1, 28:45])
              and np.allclose(V2[:, 45:56], O2[:, 62:73]),
              "stacking2 view: the block nearer the bottom goal is the cube, the bottom goal the goal, the robot as is"))
# pick_and_place seen as pushing (OBS 5.147): its first 56 numbers, the wall unseen
from step1.external.cw_client import CWPool                                          # noqa: E402
pv = object.__new__(CWPool); pv.view = "pick_and_place"; pv.blk = np.zeros(2, np.int64)
O3 = np.arange(2 * 67, dtype=np.float32).reshape(2, 67)
res.append(ok(np.array_equal(pv._seen(O3, [0, 1]), O3[:, :56]), "pick_and_place view: pushing's 56 numbers, the wall unseen"))
# object-centric perception (ADR-E54): any task's objects from its own keys; the hand-verified layouts reproduced
from step1.external import cw_objects as CO                                           # noqa: E402
RK = ["time_left_for_task", "joint_positions", "joint_velocities", "end_effector_positions"]
blk = lambda n: [f"{n}_{f}" for f in ("type", "size", "cartesian_position", "orientation", "linear_velocity", "angular_velocity")]
still = lambda n: [f"{n}_{f}" for f in ("type", "size", "cartesian_position", "orientation")]
L_push = CO.layout(RK, blk("tool_block") + still("goal_block"))
L_stack = CO.layout(RK, blk("tool_block_1") + blk("tool_block_2") + still("goal_block_1") + still("goal_block_2"))
L_pnp = CO.layout(RK, blk("tool_block") + still("goal_block") + still("obstacle"))
O5 = np.random.default_rng(0).normal(size=(2, 84)).astype(np.float32)
ob5 = CO.objects(O5, L_stack)
res.append(ok(L_push.size == 56 and L_push.objects["tool_block"]["cartesian_position"] == slice(32, 35)
              and L_push.objects["goal_block"]["cartesian_position"] == slice(49, 52)
              and L_stack.size == 84 and L_stack.objects["tool_block_2"]["cartesian_position"] == slice(49, 52)
              and L_stack.objects["goal_block_1"]["cartesian_position"] == slice(66, 69)
              and L_pnp.size == 67 and L_pnp.kind("obstacle") == "fixed" and L_pnp.objects["obstacle"]["cartesian_position"] == slice(60, 63)
              and ob5["movable"].shape == (2, 2, 16) and ob5["goal"].shape == (2, 2, 10) and ob5["fixed"].shape == (2, 0, 10)
              and np.allclose(ob5["movable"][:, 1, 3:6], O5[:, 49:52]) and np.allclose(ob5["tips"].reshape(2, 9), O5[:, 19:28]),
              "object-centric perception: pushing, stacking2 and pick_and_place laid out from their own keys (the wall fixed)"))
print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)
