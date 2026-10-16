"""Unit checks for the object-centric world model (ADR-E54; seconds on a CPU): PYTHONPATH=. python scripts/check_objworld.py

A small synthetic world: two blocks and a fixed wall at x = 0; a hand (three fingertips together) moves by a command
and drags whichever block it touches; no block passes the wall. Claims checked:
  learned   a touched block moves with the hand, an untouched one does not
  wall      a block against the wall cannot go through it, but can move away from it
  order     the predictions for a set of objects do not depend on their order (by construction)
  quaternion  the step keeps orientations unit-length
"""
from __future__ import annotations

import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_objworld as OW                                    # noqa: E402

torch.manual_seed(0); rng = np.random.default_rng(0)
ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []
H, WX, R, DT = 0.0325, 0.0, 0.05, 0.04                    # half a block; the wall's plane; touch radius; step (s)
LIM = WX - 0.0075 - H                                     # a block's centre can come no nearer the wall than this


def scene(n):
    mov = np.zeros((n, 2, 16), np.float32); mov[..., 0:3] = 2 * H; mov[..., 5] = H; mov[..., 9] = 1.0
    mov[..., 3] = rng.uniform(-0.16, LIM, (n, 2)); mov[..., 4] = rng.uniform(-0.12, 0.12, (n, 2))
    mov[..., 3] = np.where(rng.uniform(size=(n, 2)) < 0.3, LIM, mov[..., 3])            # often against the wall
    fix = np.zeros((n, 1, 10), np.float32); fix[..., 0:3] = [0.015, 0.5, 0.065]; fix[..., 5] = H; fix[..., 9] = 1.0
    who = rng.integers(0, 3, n)                                                          # touching A, B, or neither
    hand = np.where(who[:, None] < 2, mov[np.arange(n), np.minimum(who, 1), 3:5], rng.uniform(-0.15, 0.0, (n, 2)))
    hand = hand + rng.normal(0, 0.01, (n, 2))
    tips = np.zeros((n, 3, 3), np.float32); tips[..., 0:2] = hand[:, None, :]; tips[..., 2] = H
    cmd2 = rng.uniform(-0.02, 0.02, (n, 2)).astype(np.float32)
    cmd = np.tile(np.concatenate([cmd2, np.zeros((n, 1), np.float32)], 1), (1, 3))
    return mov, fix, tips, cmd


def physics(mov, tips, cmd):
    d = np.zeros(mov.shape[:2] + (12,), np.float32)
    touch = np.linalg.norm(mov[..., 3:5] - tips[:, None, 0, 0:2], axis=-1) < R
    new_x = np.minimum(mov[..., 3] + touch * cmd[:, None, 0], LIM)
    d[..., 0] = new_x - mov[..., 3]; d[..., 1] = touch * cmd[:, None, 1]
    d[..., 6:8] = d[..., 0:2] / DT - mov[..., 10:12]
    return d


T = lambda *a: [torch.as_tensor(x) for x in a]
mov, fix, tips, cmd = scene(8000)
d = physics(mov, tips, cmd)
mov_t, fix_t, tips_t, cmd_t, d_t = T(mov, fix, tips, cmd, d)
wm = OW.ObjectWorld(K=2, h=64, m=32)
wm.fit_norm(mov_t[:2000], fix_t[:2000], tips_t[:2000], cmd_t[:2000], d_t)
opt = torch.optim.Adam(wm.parameters(), lr=3e-3)
for step in range(2500):
    i = torch.as_tensor(rng.integers(0, len(mov), 256))
    loss = wm.loss(mov_t[i], fix_t[i], tips_t[i], cmd_t[i], d_t[i]); opt.zero_grad(); loss.backward(); opt.step()

# learned: hand on A, moving along y (away from nothing), B far away
mA, fA, tA, cA = scene(200)
mA[:, 0, 3] = -0.10; mA[:, 1, 3] = -0.15; mA[:, 1, 4] = 0.10; mA[:, 0, 4] = -0.05
tA[..., 0] = -0.10; tA[..., 1] = -0.05; cA[:] = np.tile([0.0, 0.015, 0.0], 3)
with torch.no_grad():
    pA = wm(*T(mA, fA, tA, cA)).mean(0).numpy()
res.append(ok(abs(pA[:, 0, 1].mean() - 0.015) < 0.004 and abs(pA[:, 1, 1]).mean() < 0.003,
              f"learned: the touched block moves with the hand ({pA[:, 0, 1].mean() * 1000:.1f} of 15 mm), the other does "
              f"not ({abs(pA[:, 1, 1]).mean() * 1000:.1f} mm)"))
# wall: A against the wall, pushed into it, and away from it
mW, fW, tW, cW = scene(200)
mW[:, 0, 3] = LIM; mW[:, 0, 4] = 0.0; mW[:, 1, 3] = -0.15; mW[:, 1, 4] = 0.10
tW[..., 0] = LIM; tW[..., 1] = 0.0
into, away = cW.copy(), cW.copy(); into[:] = np.tile([0.015, 0.0, 0.0], 3); away[:] = np.tile([-0.015, 0.0, 0.0], 3)
with torch.no_grad():
    p_in = wm(*T(mW, fW, tW, into)).mean(0).numpy(); p_out = wm(*T(mW, fW, tW, away)).mean(0).numpy()
res.append(ok(abs(p_in[:, 0, 0].mean()) < 0.004 and abs(p_out[:, 0, 0].mean() + 0.015) < 0.004,
              f"wall: pushed into the wall the block stays ({p_in[:, 0, 0].mean() * 1000:+.1f} mm), pushed away it moves "
              f"({p_out[:, 0, 0].mean() * 1000:+.1f} of -15 mm)"))
# order: swapping the two blocks swaps their predictions
with torch.no_grad():
    p12 = wm(*T(mA, fA, tA, cA)); p21 = wm(*T(mA[:, ::-1].copy(), fA, tA, cA))
res.append(ok(torch.allclose(p12, p21.flip(2), atol=1e-5), "order: the predictions do not depend on the objects' order"))
# quaternion: a step keeps orientations unit-length
q = OW.step_objects(torch.as_tensor(mA), torch.as_tensor(rng.normal(0, 0.1, (200, 2, 12)).astype(np.float32)))[..., 6:10]
res.append(ok(torch.allclose(q.norm(dim=-1), torch.ones(200, 2), atol=1e-5), "quaternion: a step keeps orientations unit"))
# planning (cw_objplan): goals matched to blocks as CausalWorld scores them; push toward a goal; reach a far block
from step1.external import cw_objplan as OP                                    # noqa: E402
pos2 = torch.tensor([[[0.0, 0.1, 0.0], [0.1, 0.0, 0.0]]]); gl2 = torch.tensor([[[0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]])
res.append(ok(float(OP.goal_cost(pos2, gl2)) < 1e-6 and abs(float(OP.goal_cost(pos2, gl2[:, :1])) ) < 1e-6,
              "goal cost: two blocks on two goals in swapped order cost nothing; one goal takes its nearest block"))
mP, fP, tP, _ = scene(4)
mP[:, 0, 3:5] = [-0.10, 0.0]; mP[:, 1, 3:5] = [-0.15, -0.10]; mP[:, :, 10:16] = 0
goals_ = torch.tensor([[[-0.10, 0.08, H]]] * 4)
tP[..., 0:2] = [-0.10, -0.01]                                                          # the hand on block A
first, _ = OP.plan(wm, *T(mP, fP, tP), goals_, rng=np.random.default_rng(1))
tF = tP.copy(); tF[..., 0:2] = [-0.02, -0.10]                                          # the hand far from A
first_far, _ = OP.plan(wm, *T(mP, fP, tF), goals_, rng=np.random.default_rng(2))
toward = np.array([-0.10, 0.0]) - np.array([-0.02, -0.10]); toward /= np.linalg.norm(toward)
push_y = float(first.view(4, 3, 3)[..., 1].mean()); push_x = float(first.view(4, 3, 3)[..., 0].mean())
far_xy = first_far.view(4, 3, 3)[..., :2].mean(1).numpy()
reach_dot = float((far_xy @ toward).mean()); reach_cos = float(((far_xy @ toward) / np.linalg.norm(far_xy, axis=1)).mean())
res.append(ok(push_y > 0.002 and push_y > 2 * abs(push_x) and reach_dot > 0.002 and reach_cos > 0.7,
              f"planning: a hand on the block pushes it toward its goal ({push_y * 1000:+.1f} mm in y, {push_x * 1000:+.1f} "
              f"sideways), a far hand reaches for it first ({reach_dot * 1000:+.1f} mm toward it, cosine {reach_cos:.2f})"))
# play (collect_objects5): any task through its layout; the hand gathers about the chosen object and moves it
import collect_objects5 as CL                                                   # noqa: E402
from step1.external import cw_objects as CO                                     # noqa: E402
RK = ["time_left_for_task", "joint_positions", "joint_velocities", "end_effector_positions"]
blk6 = lambda n: [f"{n}_{f}" for f in ("type", "size", "cartesian_position", "orientation", "linear_velocity", "angular_velocity")]
blk4 = lambda n: [f"{n}_{f}" for f in ("type", "size", "cartesian_position", "orientation")]


class FakeObjPool:
    """Two blocks and two goals (stacking2's layout); the fingertips go where commanded; a block within 5 cm of the
    hand moves with it."""
    def __init__(self, n):
        self.n, self.lay = n, CO.layout(RK, blk6("tool_block_1") + blk6("tool_block_2") + blk4("goal_block_1") + blk4("goal_block_2"))
        self.masses = []

    def __len__(self):
        return self.n

    def describe(self):
        return self.lay

    def reset(self):
        O = np.zeros((self.n, self.lay.size), np.float32); L = self.lay.objects
        for nm, xy in (("tool_block_1", (-0.1, 0.0)), ("tool_block_2", (0.1, 0.05)), ("goal_block_1", (0.0, -0.1)), ("goal_block_2", (0.0, -0.1))):
            O[:, L[nm]["size"]] = 0.065; O[:, L[nm]["cartesian_position"]] = [*xy, 0.0325]; O[:, L[nm]["orientation"]] = [0, 0, 0, 1]
        O[:, self.lay.robot["end_effector_positions"]] = np.tile([0.0, 0.1, 0.05], 3)
        self.O = O; return O.copy()

    def protocol(self, bench, names, seeds):
        return self.reset()

    def intervene_subset(self, idx, dicts):
        self.masses += [d for d in dicts]; return np.ones(len(idx), bool), self.O[list(idx)]

    def step(self, A):
        tip = self.lay.robot["end_effector_positions"]; mv = (A - self.O[:, tip]).reshape(-1, 3, 3).mean(1)
        hand = A.reshape(-1, 3, 3).mean(1)
        for nm in ("tool_block_1", "tool_block_2"):
            pos = self.lay.objects[nm]["cartesian_position"]
            near = np.linalg.norm(self.O[:, pos][:, :2] - hand[:, :2], axis=1) < 0.05
            self.O[near, pos] = self.O[near, pos] + mv[near]
        self.O[:, tip] = A
        return self.O.copy(), np.zeros(self.n), np.zeros(self.n, bool), [{} for _ in range(self.n)]


fp = FakeObjPool(8)
recP = CL.collect(fp, fp.describe(), np.random.default_rng(0), episodes=2, ep_len=60, log=lambda *x: None, task="stacking2",
                  worlds=["P10"])
movedP = np.abs(recP["mov2"][..., 3:6] - recP["mov"][..., 3:6]).sum(-1)
res.append(ok(recP["mov"].shape == (2 * 60 * 8, 2, 16) and recP["cmd"].shape == (960, 9) and (movedP > 0).mean() > 0.2
              and all(set(d) >= {"tool_block_1", "tool_block_2", "floor_friction"} for d in fp.masses)
              and all(0.015 <= d["tool_block_1"]["mass"] <= 0.045 for d in fp.masses),   # P10: space A
              f"play: two blocks recorded through the layout; the hand moved a block in {(movedP > 0).mean():.0%} of steps; "
              f"each episode drew every block's mass (15-100 g) and the frictions"))
# the change between two states inverts the step; the trainer learns play; the planner test runs end to end
mv1 = torch.as_tensor(mA); dd = torch.as_tensor(rng.normal(0, 0.05, (200, 2, 12)).astype(np.float32))
mv2 = OW.step_objects(mv1, dd)
back = OW.step_objects(mv1, OW.delta_objects(mv1, mv2))
res.append(ok(torch.allclose(back[..., :6], mv2[..., :6], atol=1e-5) and torch.allclose(back[..., 10:], mv2[..., 10:], atol=1e-5)
              and torch.allclose((back[..., 6:10] * mv2[..., 6:10]).sum(-1).abs(), torch.ones(200, 2), atol=1e-4),
              "change: the change between two states, stepped, gives the second state back"))
import train_objworld5 as TR                                                    # noqa: E402
import cw_objplan_test5 as PT                                                   # noqa: E402
fake = {k: torch.as_tensor(v) for k, v in recP.items() if k in ("mov", "fix", "tips", "cmd", "mov2")}
fake["d"] = OW.delta_objects(fake["mov"], fake["mov2"])
tr_, va_ = TR.split(fake)
wm_f = TR.train({"stacking2": tr_}, steps=800, dev="cpu", K=2, h=64, m=32, log=lambda *x: None)
e_all, _ = TR.explained(wm_f, va_)
fs_ = PT.run(FakeObjPool(4), FakeObjPool(4).describe(), wm_f, "stacking2", "P0", [0, 1, 2, 3], 3, "cpu",
             np.random.default_rng(0), plan_kw=dict(N=32, iters=2, elite=8))
res.append(ok(e_all > 0.5 and fs_.shape == (4,),
              f"train and test: the model explains {e_all:.0%} of held-out play's motion; the planner test runs end to end"))
# many blocks (towers, creative stacks): beyond 720 matches the goal cost matches greedily, and still finds blocks
# sitting on their goals in any order
pos7 = torch.rand(3, 7, 3); perm = torch.randperm(7)
gl7 = pos7[:, perm]
c7, m7, _ = OP.goal_cost(pos7, gl7, return_match=True)
res.append(ok(float(c7.max()) < 1e-6 and torch.equal(m7[0], perm), "many blocks: seven blocks on seven goals, matched "
              "greedily, cost nothing"))
print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)
