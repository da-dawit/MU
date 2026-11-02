"""Checks MU_TURN (OBS 5.234; cw_think: a goal is a pose, a carried block turned to the goal's yaw), in seconds,
without the simulator:
  python scripts/check_cw_turn.py
a. off, or with nothing left to turn: the controller's targets, next phases and progress are those of the code
   without the turn;
b. on, the goal a quarter of 30 degrees off: the gripping fingers go round the block's centre by TURN_STEP, the
   right way; the finger not gripping does not;
c. the nearest way round: a square top repeats every 90 degrees, an oblong one every 180;
d. carried to its place, the block is lowered only once turned (or after TURN_WAIT steps);
e. a subgoal at its place but turned wrong is not met with the turn, and is without it;
f. the felt progress counts the turn still to make;
g. MU_TURN=2 (OBS 5.235): turned as with 1, lowered after TURN_WAIT2 steps however it is turned;
h. MU_TURN=2: a subgoal at its place is met, however it is turned (a placed block is not taken up again);
i. MU_TURN_LEAD=1 (OBS 5.269): the gripping fingers go round by the carry's lead over their reach (c_s / r) when more
   is left to turn, by what is left when less; the third stays; off, as b.
"""
import importlib
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def think(turn):
    os.environ["MU_TURN"] = str(int(turn))
    from step1.external import cw_think
    return importlib.reload(cw_think)


def quat(yaw):
    return np.array([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])


def scene(TK, block_yaw=0.0, goal_yaw=0.0, at_goal=True, n_in=5, size=(0.065, 0.065, 0.065)):
    blk = np.zeros(16); blk[0:3] = size; blk[3:6] = (0.0, 0.0, 0.08); blk[6:10] = quat(block_yaw)
    goal = np.array([0.0, 0.0, 0.08]) if at_goal else np.array([0.10, 0.0, 0.08])
    h = size[0] / 2 + TK.TIP_R
    tips = np.array([[h, 0.0, 0.08], [-h, 0.0, 0.08], [0.0, 0.0, 0.20]])
    T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt)[None]
    plan = TK.Plan(face=T([0, 2, -1], torch.long), lat=T([0.0, 0.0, 0.0]), hfrac=T([0.0, 0.0, 0.0]), depth=T(0.01),
                   rate=T(0.005), goal=T(goal), carry_z=T(0.08), release=T(True, torch.bool), block=T(0, torch.long),
                   safe_z=T(0.12), use=T([True, True, False], torch.bool), yaw=T(goal_yaw),
                   sym=T(TK.top_symmetry(size)))
    home = T([[0.1, 0.1, 0.2], [-0.1, 0.1, 0.2], [0.0, -0.1, 0.2]])
    return dict(phase=T(TK.CARRY, torch.long), n_in=T(n_in, torch.long), plan=plan, blk=T(blk), tips=T(tips),
                home=home, rest_z=T(0.0325))


def run(TK, sc):
    tgt, nxt, touching, metric = TK.controller(sc["phase"], sc["n_in"], sc["plan"], sc["blk"], sc["tips"], sc["home"],
                                               sc["rest_z"])
    return tgt.view(3, 3).numpy(), int(nxt[0]), float(metric[0])


ok = True
off = think(False)
t0, n0, m0 = run(off, scene(off, goal_yaw=math.radians(30)))
on = think(True)
t1, n1, m1 = run(on, scene(on, goal_yaw=0.0))                   # nothing to turn
same = np.allclose(t0, t1) and n0 == n1 and abs(m0 - m1) < 1e-9
off = think(False)
t2, n2, m2 = run(off, scene(off, goal_yaw=0.0))
same &= np.allclose(t0, t2) and n0 == n2 and abs(m0 - m2) < 1e-9
print(f"a. off (goal turned or not), and on with nothing to turn: the same targets, phases and progress: {same}"); ok &= same

on = think(True)
t3, _, _ = run(on, scene(on, goal_yaw=math.radians(30)))
c = np.array([0.0, 0.0])
ang = lambda p: math.atan2(p[1] - c[1], p[0] - c[0])
turned = [math.remainder(ang(t3[i, :2]) - ang(t2[i, :2]), 2 * math.pi) for i in (0, 1)]
fine = all(abs(d - on.TURN_STEP) < 1e-4 for d in turned) and np.allclose(t3[2], t2[2])
print(f"b. on: the gripping fingers go round by {math.degrees(turned[0]):.2f} and {math.degrees(turned[1]):.2f} degrees "
      f"(TURN_STEP {math.degrees(on.TURN_STEP):.2f}), the third stays: {fine}"); ok &= fine

sq, ob = on.top_symmetry((0.065, 0.065, 0.065)), on.top_symmetry((0.10, 0.05, 0.05))
cases = [(on.turn_left(math.radians(100), 0.0, sq), 10.0), (on.turn_left(math.radians(100), 0.0, ob), -80.0),
         (on.turn_left(math.radians(-50), 0.0, sq), 40.0), (on.turn_left(math.radians(30), math.radians(30), sq), 0.0)]
near = all(abs(math.degrees(v) - want) < 1e-6 for v, want in cases)
print(f"c. the nearest way round: {[round(math.degrees(v), 1) for v, _ in cases]} (want 10, -80, 40, 0): {near}"); ok &= near

_, nw, _ = run(on, scene(on, goal_yaw=math.radians(30), n_in=5))
_, nl, _ = run(on, scene(on, goal_yaw=math.radians(2), n_in=5))
_, nt, _ = run(on, scene(on, goal_yaw=math.radians(30), n_in=on.TURN_WAIT))
waits = nw == on.CARRY and nl == on.LOWER and nt == on.LOWER
print(f"d. at its place: still carried while 30 degrees off ({on.PHASES[nw]}), lowered when 2 off ({on.PHASES[nl]}) "
      f"or after TURN_WAIT ({on.PHASES[nt]}): {waits}"); ok &= waits

mov = np.zeros((1, 16)); mov[0, 0:3] = 0.065; mov[0, 3:6] = (0.0, 0.0, 0.0325); mov[0, 6:10] = quat(0.0)
goals = np.zeros((1, 16)); goals[0, 0:3] = 0.065; goals[0, 3:6] = (0.0, 0.0, 0.0325); goals[0, 6:10] = quat(math.radians(30))
met_on = on.subgoals(mov, goals, np.zeros((0, 16)))
off = think(False); met_off = off.subgoals(mov, goals, np.zeros((0, 16)))
pose = len(met_on) == 1 and abs(met_on[0]["yaw"] - math.radians(30)) < 1e-9 and met_off == []
print(f"e. at its place, turned 30 degrees wrong: a subgoal with the turn ({len(met_on)}), met without it ({len(met_off)}): "
      f"{pose}"); ok &= pose

on = think(True)
_, _, ma = run(on, scene(on, goal_yaw=math.radians(30), at_goal=False))
_, _, mb = run(on, scene(on, goal_yaw=math.radians(10), at_goal=False))
counts = mb > ma + 0.9 * on.TURN_W * math.radians(20)
print(f"f. progress: 10 degrees still to turn feels {mb - ma:+.4f} better than 30: {counts}"); ok &= counts
two = think(2)
_, n2w, _ = run(two, scene(two, goal_yaw=math.radians(30), n_in=5))
_, n2t, _ = run(two, scene(two, goal_yaw=math.radians(30), n_in=two.TURN_WAIT2))
t4, _, _ = run(two, scene(two, goal_yaw=math.radians(30)))
g_ok = n2w == two.CARRY and n2t == two.LOWER and np.allclose(t4, t3)
print(f"g. MU_TURN=2: turned as with 1 ({np.allclose(t4, t3)}), lowered after TURN_WAIT2 = {two.TURN_WAIT2} steps however "
      f"turned ({two.PHASES[n2t]}): {g_ok}"); ok &= g_ok
met2 = two.subgoals(mov, goals, np.zeros((0, 16)))
h_ok = met2 == []
print(f"h. MU_TURN=2: at its place, turned 30 degrees wrong, the subgoal is met by its place ({len(met2)} left): {h_ok}"); ok &= h_ok
os.environ["MU_TURN_LEAD"] = "1"; lead = think(2); lead_on = lead.TURN_LEAD       # (reloading changes the module itself)
t5, _, _ = run(lead, scene(lead, goal_yaw=math.radians(30)))
t6, _, _ = run(lead, scene(lead, goal_yaw=math.radians(2)))
want = (lead.STEP / 2) / (0.065 / 2 + lead.TIP_R)
turned5 = [math.remainder(ang(t5[i, :2]) - ang(t2[i, :2]), 2 * math.pi) for i in (0, 1)]
turned6 = [math.remainder(ang(t6[i, :2]) - ang(t2[i, :2]), 2 * math.pi) for i in (0, 1)]
os.environ["MU_TURN_LEAD"] = "0"; plain = think(2)
t7, _, _ = run(plain, scene(plain, goal_yaw=math.radians(30)))
i_ok = (lead_on is True and all(abs(d - want) < 1e-4 for d in turned5) and np.allclose(t5[2], t2[2])
        and all(abs(d - math.radians(2)) < 1e-4 for d in turned6) and plain.TURN_LEAD is False and np.allclose(t7, t3))
print(f"i. MU_TURN_LEAD: round by {math.degrees(turned5[0]):.2f} degrees (the carry's lead over the reach: "
      f"{math.degrees(want):.2f}), by {math.degrees(turned6[0]):.2f} when 2 are left; off as b: {i_ok}"); ok &= i_ok
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
