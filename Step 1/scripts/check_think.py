"""Unit checks for MU-3's thinking (cw_think; math/18; seconds on a CPU): PYTHONPATH=. python scripts/check_think.py

  episodes   MU's lucky lifts are found in a real play record (pick_and_place, the first play), with the grip felt
  grip       a felt grip maps onto any block: points on its surface, normals outward, and rotating the scene rotates them
  compose    goals become ordered subgoals: supporters first, supported goals placed and let go, goals in the air held,
             anything in the way carried over
  pinch      in a toy world where a block moves only when pinched from opposite faces, MU-3 recalls one felt lift and
             lifts a block over a wall to its goal, and holds another in the air at its goal
  imagine    imagination runs the same controller in learned models and scores every candidate
"""
from __future__ import annotations

import math, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import cw_think as TK                                        # noqa: E402
from step1.external import cw_objworld as OW                                     # noqa: E402

ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
res = []
torch.manual_seed(0); rng = np.random.default_rng(0)
HOME = np.array([[-0.059, 0.159, 0.056], [0.167, -0.028, 0.056], [-0.108, -0.131, 0.056]], np.float32)   # at rest

# episodes: the lucky lifts in a real play record (if the record is here)
rec = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "box_cw", "cw_objects5", "pick_and_place.npz")
if os.path.exists(rec):
    z = np.load(rec)
    eps = TK.lift_episodes(z["mov"], z["tips"], z["cmd"], n=64, ep_len=250, min_rise=0.05, source="pnp play1")
    big = max(eps, key=lambda e: e.rise) if eps else None
    res.append(ok(len(eps) >= 5 and big is not None and big.touching.sum() >= 2 and 0.003 <= big.depth <= 0.03,
                  f"episodes: {len(eps)} lifts of 5 cm or more in pick-and-place's play; the best rose "
                  f"{big.rise * 100:.0f} cm, {int(big.touching.sum())} fingers touching, squeeze {big.depth * 1000:.0f} mm, "
                  f"contact heights {np.round(big.hfrac, 2).tolist()} of half the block"))
else:
    print("skip episodes: no play record here")

# grip: a felt grip mapped onto any block by its structure (opposite faces stay opposite)
pinch_ep = TK.Episode(face=np.array([-1, 0, 2]), lat=np.zeros(3), hfrac=np.array([0.0, 0.2, 0.2]),
                      touching=np.array([False, True, True]), depth=0.01, rate=0.004, size=np.array([0.065] * 3),
                      rise=0.12, held=80, source="toy")
def cube_at(x, y, yaw_):
    b = np.zeros(16, np.float32); b[0:3] = 0.065; b[3:6] = [x, y, 0.0325]
    b[6:10] = [0, 0, math.sin(yaw_ / 2), math.cos(yaw_ / 2)]; return b
ok_rel, ok_geo = True, True
for (x, y, yw) in [(0.0, 0.0, 0.0), (0.0, -0.09, 0.4), (0.08, 0.05, -1.0), (-0.1, 0.0, 2.5)]:
    b = cube_at(x, y, yw); faces, cost = TK.map_grip(pinch_ep, b, HOME)
    u = faces[faces >= 0]
    ok_rel &= len(u) == 2 and (u[0] - u[1]) % 4 == 2                       # two fingers (any two: roles may slip), opposite
    bt = torch.as_tensor(b)[None]; fc = torch.as_tensor(np.where(faces < 0, 0, faces))[None]
    pp, nn_ = TK.grip_points(bt, fc, torch.zeros(1, 3), torch.as_tensor(pinch_ep.hfrac, dtype=torch.float32)[None])
    sd, _ = OW.box_sdf(pp, bt[:, None].expand(-1, 3, -1))
    ok_geo &= float(sd.abs().max()) < 1e-5 and bool((((pp - bt[:, None, 3:6]) * nn_).sum(-1) > 0).all())
ang = 0.7; Rz = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1.0]], np.float32)
b0 = cube_at(0.0, -0.09, 0.4); f0, _ = TK.map_grip(pinch_ep, b0, HOME)
b1 = cube_at(*(Rz @ b0[3:6])[:2], 0.4 + ang); f1, _ = TK.map_grip(pinch_ep, b1, (HOME @ Rz.T).astype(np.float32))
res.append(ok(ok_rel and ok_geo and np.array_equal(f0, f1),
              "grip: a felt two-finger pinch maps onto blocks anywhere, at any yaw: two fingers (which two may slip) on "
              "opposite faces (the relation, not the bearing), points on the surface with outward normals; rotating the "
              "whole scene keeps the same fingers on the same faces (the mapping is equivariant)"))
wall_y = np.array([[0.5, 0.015, 0.065, 0, 0, 0.0325, 0, 0, 0, 1]], np.float32)
fw, cw = TK.map_grip(pinch_ep, cube_at(0.0, -0.09, 0.0), HOME, others=wall_y, walls=wall_y)
reach_ok = all(TK._reachable(HOME[i], [0.0, -0.09, 0.0325], wall_y) for i in np.flatnonzero(fw >= 0))
res.append(ok(np.isfinite(cw) and (fw >= 0).sum() == 2 and fw[0] == -1 and reach_ok,
              f"reach: beside a wall the pinch is taken by the two fingers on the near side (faces {fw.tolist()}): the "
              f"finger whose way to the block crosses the wall is not used"))

# compose: subgoals from core knowledge
cube = lambda x, y, z_, s=0.065: np.array([s, s, s, x, y, z_, 0, 0, 0, 1] + [0] * 6, np.float32)
gbox = lambda x, y, z_, s=0.065: np.array([s, s, s, x, y, z_, 0, 0, 0, 1], np.float32)
tower_goals = np.stack([gbox(0, 0, 0.0325 + 0.065 * i) for i in (2, 0, 1)])
tower_blocks = np.stack([cube(-0.1 + 0.05 * i, -0.1, 0.0325) for i in range(3)])
sg = TK.subgoals(tower_blocks, tower_goals, np.zeros((0, 10), np.float32))
pick = TK.subgoals(np.stack([cube(0, 0, 0.0325)]), np.stack([gbox(0, 0, 0.15)]), np.zeros((0, 10), np.float32))
wall = np.array([[0.5, 0.015, 0.065, 0, 0, 0.0325, 0, 0, 0, 1]], np.float32)
pnp = TK.subgoals(np.stack([cube(0, -0.09, 0.0325)]), np.stack([gbox(0, 0.09, 0.0325)]), wall)
res.append(ok(np.allclose([s_["goal"][2] for s_ in sg], [0.0325, 0.0975, 0.1625]) and all(s_["release"] for s_ in sg)
              and not pick[0]["release"] and pnp[0]["release"] and pnp[0]["carry_z"] >= 0.065 + 0.0325 + 0.02 - 1e-6,
              f"compose: a stack's goals in order {[round(float(s_['goal'][2]), 3) for s_ in sg]} (supporters first), each placed "
              f"and let go; a goal in the air is held; over a wall the block is carried at {pnp[0]['carry_z']:.3f} m"))


# pinch: a toy world where a block moves only when pinched from opposite faces
class Pinch:
    """Kinematic tips (at most STEP a step, never inside the block); the block moves with the tips while two touching
    tips press from roughly opposite faces, otherwise it rests on the floor."""
    def __init__(self, B, start, size=0.065):
        self.B, self.s = B, size
        self.blk = torch.zeros(B, 16); self.blk[:, 0:3] = size; self.blk[:, 3:6] = torch.as_tensor(start); self.blk[:, 9] = 1
        self.tips = torch.as_tensor(HOME)[None].repeat(B, 1, 1)

    def step(self, targets):
        tg = torch.as_tensor(targets).view(self.B, 3, 3)
        want = self.tips + torch.clamp(tg - self.tips, -TK.STEP, TK.STEP)
        sd, nrm = OW.box_sdf(self.tips, self.blk[:, None].expand(-1, 3, -1))
        touch = (sd - TK.TIP_R) < 0.003
        tsd, _ = OW.box_sdf(tg, self.blk[:, None].expand(-1, 3, -1))
        press = touch & (tsd < TK.TIP_R)
        opp = torch.zeros(self.B, dtype=torch.bool)
        for i in range(3):
            for j in range(i + 1, 3):
                opp |= press[:, i] & press[:, j] & ((nrm[:, i] * nrm[:, j]).sum(-1) < -0.5)
        mv = ((want - self.tips) * press[..., None]).sum(1) / press.sum(1, keepdim=True).clamp_min(1)
        self.blk[:, 3:6] = torch.where(opp[:, None], self.blk[:, 3:6] + mv, self.blk[:, 3:6])
        self.blk[:, 5] = torch.where(opp, self.blk[:, 5].clamp_min(self.s / 2), torch.full_like(self.blk[:, 5], self.s / 2))
        from step1.external.cw_objplan import solid
        self.tips = solid(want, self.blk[:, None], TK.TIP_R)

    def ob(self, goal, fix):
        return dict(movable=self.blk[:, None].numpy().copy(), fixed=np.repeat(fix[None], self.B, 0),
                    goal=np.repeat(goal[None], self.B, 0), tips=self.tips.numpy().copy())


mem = TK.Memory(); mem.write(pinch_ep)
w1 = Pinch(2, [0.0, -0.09, 0.0325]); goal1 = np.stack([gbox(0, 0.09, 0.0325)])
mind = TK.Thinker(None, None, mem, 2, imagine_on=False); mind.reset(w1.ob(goal1, wall))
peak = 0.0
for t in range(300):
    w1.step(mind.act(w1.ob(goal1, wall))); peak = max(peak, float(w1.blk[0, 5]))
end1 = w1.blk[:, 3:6].numpy()
w2 = Pinch(2, [0.0, 0.0, 0.0325]); goal2 = np.stack([gbox(0, 0, 0.15)])
mind2 = TK.Thinker(None, None, mem, 2, imagine_on=False); mind2.reset(w2.ob(goal2, np.zeros((0, 10), np.float32)))
for t in range(200):
    w2.step(mind2.act(w2.ob(goal2, np.zeros((0, 10), np.float32))))
end2 = w2.blk[:, 3:6].numpy()
res.append(ok(np.linalg.norm(end1 - goal1[0, 3:6], axis=-1).max() < 0.015 and peak > 0.065 + 0.0325
              and np.linalg.norm(end2 - goal2[0, 3:6], axis=-1).max() < 0.015,
              f"pinch: one felt lift, recalled and mapped, carries a block over a wall to its goal (ends "
              f"{np.linalg.norm(end1 - goal1[0, 3:6], axis=-1).max() * 1000:.0f} mm away, peak {peak * 100:.1f} cm; "
              f"events {mind.events[0]}) and holds another in the air at its goal ({np.linalg.norm(end2 - goal2[0, 3:6], axis=-1).max() * 1000:.0f} mm)"))

# imagine: the controller in learned models
wm = OW.ObjectWorld(K=2, h=32, m=16); hm = OW.HandWorld(K=2, h=32, m=16)
ob = Pinch(2, [0.0, -0.09, 0.0325]).ob(goal1, wall)                                      # a fresh, unsolved world
mind3 = TK.Thinker(wm, hm, mem, 2, n_recall=1, n_vary=3, H=20, imagine_on=True); mind3.reset(ob)
a = mind3.act(ob)
res.append(ok(a.shape == (2, 9) and np.isfinite(a).all() and mind3.plan is not None,
              "imagine: candidates are imagined in learned world and hand models and the best is acted"))
print(f"\n{sum(res)} of {len(res)} checks pass")
sys.exit(0 if all(res) else 1)
