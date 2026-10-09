"""MU-Bench suite task PUSH: slide a puck across a table into a far zone without pushing it off the edge.

The world. A puck lies on a table at the start mark. The table ends D_EDGE = 0.30 m in front of it (a real edge: past it the
puck tips over and falls to the floor). The far zone is the last stretch of table, displacement [D_LO, D_EDGE).
The action. A paddle (kinematic: position-controlled, as a stiff robot wrist) starts touching the puck's back face and
pushes it for a fixed stroke of T_STROKE s along a smooth velocity profile up to v = K_V x level (m/s), then retracts at
once. The puck leaves the paddle at ~v and slides until friction stops it: displacement d ~ s(level) + v^2 / (2 mu g).
The hidden property: the puck's sliding friction mu on this table (ObjectSpec.friction). The table's own friction is tiny
and MuJoCo combines frictions by max, so the puck's mu governs the slide. Mass varies too, but a kinematic pusher sets
the release speed whatever the mass, so mass does not change the need (as in the real world for a stiff pusher).
Monotone window physics (the suite contract): too gentle a push stops short (reversible: fetch it and push again); a
push at or above the puck's FALLING level sends it off the edge (irreversible: the object is lost, felt['broke'] = 1).
In level terms the window is about sqrt((D_EDGE - s) / (D_LO - s)) ~ 1.95-2.0 wide for every mu.

What the robot FEELS after a push (keys of the suite contract):
  lifted   — 1.0 if the puck came to rest in the zone; short of it, d / D_LO clipped to [0, 0.69]; 0 if it fell
  broke    — 1 if it went over the edge (d >= D_EDGE)
  slip     — 1 - lifted when it did not fall
  peak     — level / 100;  effort — level x stroke time / 100;  pain — 0 (nothing here burns)
  heft     — the felt drag of the slide: the puck's deceleration after release, in g, x HEFT_SCALE (a "sticky" puck
             stops quickly). Measured from the simulated slide, given after EVERY push (and probe), the same whatever the
             level (it reads the puck, not the push). Like the grasp task's felt weight it GROWS with the level the puck
             needs, so MU's innate reading of feel (heavier-feeling things need more) holds here as well.
  load     — = heft
  airborne — 1 if the push landed in the zone; for the probe (level 3): the gentlest level already suffices
The probe is a test push at level 3 after which the puck is put back at the start mark (the object is not finished).
"""
from __future__ import annotations

import numpy as np
import mujoco

from ..env import Family, ObjectSpec, sample_object      # noqa: F401  (sample_object: the suite samples with it)
from . import Task

# ---------------------------------------------------------------------------------------------------- the push physics
K_V = 0.06                      # release speed per action level (m/s): level 3 -> 0.18 m/s, level 30 -> 1.8 m/s
T_STROKE = 0.03                 # s: the paddle's stroke (smoothstep velocity 0 -> v), then it retracts
D_LO, D_EDGE = 0.08, 0.30       # m: the far zone [D_LO, D_EDGE) of puck displacement; the table ends at D_EDGE
G = 9.81
HEFT_SCALE = 2.5                # heft = HEFT_SCALE x felt deceleration / g
TOP = 0.4                       # table top height
PUSHER_HX = 0.004               # paddle half-thickness
X_EDGE = 0.30                   # the table's far edge (the puck's COM starts at x = 0)

# Calibrated analytic model of the simulated push (see scripts/test_task_push.py; fitted on the simulation):
#   d(level, mu) = A_STROKE * level + B_SLIDE * level^2 / mu
A_STROKE = K_V * T_STROKE / 2   # the distance the paddle carries the puck (m per level)
B_SLIDE = K_V ** 2 / (2 * G)    # the free slide (m mu per level^2)


def push_distance(level: float, mu: float) -> float:
    """Analytic displacement of the puck after a push at `level` (calibrated to the simulation)."""
    return A_STROKE * level + B_SLIDE * level ** 2 / mu


def level_for(d: float, mu: float) -> float:
    """The level whose push slides a puck of friction mu exactly d (root of the analytic model)."""
    a, b = B_SLIDE / mu, A_STROKE
    return float((-b + np.sqrt(b * b + 4 * a * d)) / (2 * a))


def need_level(mu: float) -> float:
    """The gentlest level that reaches the zone."""
    return level_for(D_LO, mu)


def break_level(mu: float) -> float:
    """The level at which the puck leaves the table (break_force, in LEVEL units)."""
    return level_for(D_EDGE, mu)


XML = f"""
<mujoco model="mubench_push">
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="1"/>
  <default><geom condim="3" solref="0.005 1" solimp="0.95 0.99 0.001"/></default>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.8 0.8 0.8 1" friction="0.6 0.005 0.0001"/>
    <geom name="table" type="box" pos="0 0 {TOP / 2}" size="{X_EDGE} 0.3 {TOP / 2}" rgba="0.6 0.45 0.3 1"
          friction="0.001 0.001 0.0001"/>
    <geom name="zone" type="box" pos="{(D_LO + D_EDGE) / 2} 0 {TOP + 0.0004}" size="{(D_EDGE - D_LO) / 2} 0.12 0.0004"
          rgba="0.3 0.75 0.35 0.5" contype="0" conaffinity="0"/>
    <body name="pusher" pos="0 0 {TOP + 0.031}">
      <joint name="px" type="slide" axis="1 0 0"/>
      <geom name="pusherg" type="box" size="{PUSHER_HX} 0.06 0.03" mass="50" rgba="0.2 0.2 0.25 1" contype="0" conaffinity="0"/>
    </body>
    <body name="puck" pos="0 0 {TOP + 0.02}">
      <freejoint name="puckj"/>
      <geom name="puckg" type="box" size="0.03 0.03 0.01" mass="0.15" rgba="0.1 0.1 0.1 1" friction="0.5 0.001 0.0001"/>
    </body>
  </worldbody>
  <contact><pair geom1="pusherg" geom2="puckg" condim="1" solref="0.004 1" solimp="0.95 0.99 0.001"/></contact>
</mujoco>
"""


class PushEnv:
    """One simulated table. reset(obj) places a puck at the start mark; attempt(level) pushes it and returns the felt."""

    FELT = ("lifted", "broke", "slip", "peak", "pain", "effort", "heft", "load", "airborne")

    def __init__(self, seed: int = 0):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "puckg")
        self.bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "puck")
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "puckj")
        self.qa, self.va = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "px")
        self.qp, self.vp = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        self.rng = np.random.default_rng(seed)
        self.obj = None
        self.last = {}                                   # diagnostics of the last push (d, mu_felt, steps, ...)

    # ------------------------------------------------------------------ placing the puck
    def reset(self, obj: ObjectSpec):
        m, d = self.model, self.data
        g, b = self.gid, self.bid
        hx, hy, hz = (float(s) for s in obj.size)
        # physics: every puck slides as a flat box (robust face contacts); "round" is part of its APPEARANCE only
        m.geom_size[g] = (hx, hy, hz)
        # the collision bounds must follow the new size, or MuJoCo culls the table contact for a puck larger than the
        # compiled geom until it has sunk mm deep into the table (a force spike that launches it): geom AND body BVH
        m.geom_rbound[g] = float(np.sqrt(hx * hx + hy * hy + hz * hz))
        m.geom_aabb[g] = (0.0, 0.0, 0.0, hx, hy, hz)
        a = int(m.body_bvhadr[b])
        m.bvh_aabb[a:a + int(m.body_bvhnum[b])] = (0.0, 0.0, 0.0, hx, hy, hz)
        m.geom_rgba[g] = np.concatenate([obj.rgb, [1.0]])
        m.geom_friction[g] = (obj.friction, 0.001, 0.0001)
        m.body_mass[b] = obj.mass
        m.body_inertia[b] = obj.mass * np.array([hy * hy + hz * hz, hx * hx + hz * hz, hx * hx + hy * hy]) / 3.0
        mujoco.mj_setConst(m, d)
        mujoco.mj_resetData(m, d)
        d.qpos[self.qa:self.qa + 3] = (0.0, 0.0, TOP + hz)
        d.qpos[self.qa + 3:self.qa + 7] = (1.0, 0.0, 0.0, 0.0)
        d.qpos[self.qp] = -(hx + PUSHER_HX + 2e-4)               # the paddle touches the puck's back face
        mujoco.mj_forward(m, d)
        for _ in range(10):                                        # settle on the table (20 ms)
            mujoco.mj_step(m, d)
        d.qvel[:] = 0.0
        d.time = 0.0
        mujoco.mj_forward(m, d)
        self.start = (d.qpos.copy(), d.qvel.copy())
        self.x0, self.z0 = float(d.qpos[self.qa]), float(d.qpos[self.qa + 2])
        obj.break_force = break_level(obj.friction)               # LEVEL units: the push that sends it off the edge
        self.obj, self.hx = obj, hx
        self._oracle = None
        return obj.appearance()

    def _restore(self):
        m, d = self.model, self.data
        d.qpos[:], d.qvel[:] = self.start[0], self.start[1]
        d.time = 0.0
        mujoco.mj_forward(m, d)

    # ------------------------------------------------------------------ one push
    def _push(self, level: float) -> dict:
        m, d = self.model, self.data
        self._restore()
        level = float(np.clip(level, 0.0, 40.0))
        v = K_V * level
        dt = m.opt.timestep
        n = max(int(round(T_STROKE / dt)), 1)
        qa, va, qp, vp = self.qa, self.va, self.qp, self.vp
        xp0 = float(d.qpos[qp])
        T = n * dt
        xs = lambda tau: v * T * (tau ** 3 - 0.5 * tau ** 4)         # paddle travel: smoothstep velocity 0 -> v
        for k in range(n):                                           # the stroke (kinematic paddle)
            d.qpos[qp] = xp0 + xs(k / n)
            d.qvel[vp] = (xs((k + 1) / n) - xs(k / n)) / dt
            mujoco.mj_step(m, d)
        d.qpos[qp] = xp0 + xs(1.0) - 0.01                            # release: the paddle snaps back 1 cm
        d.qvel[vp] = 0.0
        mujoco.mj_forward(m, d)
        x_rel, v_rel = float(d.qpos[qa]), float(d.qvel[va])
        x_last, v_last = x_rel, v_rel
        fell, still, steps = False, 0, n
        z_fall = self.z0 - 0.01
        x_on = X_EDGE - 0.002
        chunk = 5
        while d.time < 4.0:                                          # the free slide
            mujoco.mj_step(m, d, nstep=chunk)
            steps += chunk
            x, z, vx = float(d.qpos[qa]), float(d.qpos[qa + 2]), float(d.qvel[va])
            if z < z_fall:
                fell = True
                break
            if x < x_on:
                x_last, v_last = x, vx
            if abs(vx) < 1e-3 and abs(float(d.qvel[va + 1])) < 1e-3:
                still += 1
                if still >= 2:
                    break
            else:
                still = 0
        x_end = float(d.qpos[qa])
        disp = x_end - self.x0
        broke = fell or (x_end >= X_EDGE)
        if not broke and x_end - x_rel > 1e-6:                    # felt drag: v^2 / (2 g s) over the free slide
            mu_felt = v_rel ** 2 / (2 * G * (x_end - x_rel))
        elif broke and x_last - x_rel > 5e-3:
            mu_felt = max(v_rel ** 2 - v_last ** 2, 0.0) / (2 * G * (x_last - x_rel))
        else:
            mu_felt = 0.0
        self.last = dict(level=level, d=disp, fell=float(fell), mu_felt=mu_felt, v_rel=v_rel, x_rel=x_rel - self.x0,
                         steps=steps, t=float(d.time))
        felt = dict(lifted=0.0, broke=0.0, slip=0.0, peak=level / 100.0, pain=0.0, effort=level * T / 100.0,
                    heft=0.0, load=0.0, airborne=0.0)
        if broke:
            felt["broke"] = 1.0
        elif disp >= D_LO:
            felt["lifted"] = 1.0
            felt["airborne"] = 1.0
        else:
            felt["lifted"] = float(np.clip(disp / D_LO, 0.0, 0.69))
        felt["slip"] = 0.0 if broke else 1.0 - felt["lifted"]
        felt["heft"] = felt["load"] = float(np.clip(HEFT_SCALE * mu_felt, 0.0, 5.0))
        return felt

    def attempt(self, force: float, speed: float = 0.3, lift: float = 0.15):
        """One real push at action level `force` (3..30); `speed` and `lift` are the grasp task's and are ignored."""
        return self._push(force)

    def probe(self, force: float = 3.0, speed: float = 0.1, lift: float = 0.03):
        """The gentle test push (level 3): a trial slide, then the puck is put back at the start mark."""
        felt = self._push(force)
        self._restore()
        return felt

    # ------------------------------------------------------------------ the oracle's knowledge
    def need(self) -> float:
        return need_level(self.obj.friction)

    def oracle_force(self):
        """The gentlest level in FORCES that lands the current puck in the zone without risking the edge (margin x1.2):
        SIMULATED, as the drawer task's (the analytic model is off by a few percent right at the zone's near edge)."""
        if self._oracle is None:
            from ..mu2 import FORCES
            safe = [float(L) for L in FORCES if L * 1.2 < self.obj.break_force]
            ok = next((L for L in safe if (lambda f: f["lifted"] >= 0.7 and not f["broke"])(self._push(L))), None)
            self._restore()
            self._oracle = ok if ok is not None else (safe[-1] if safe else float(FORCES[0]))
        return self._oracle

    def breaks_at(self, F: float) -> bool:
        return F * 1.2 >= self.obj.break_force


def _fam(name, shape, rgb, size, mass, mu):
    """A puck family; break_force (level units) is derived from friction (reset() sets each object's exact value)."""
    return Family(name, shape, rgb, size, mass, mu, (break_level(mu[0]), break_level(mu[1])))


# Families: shape (0 box / 1 cylinder), colour, half-extents (x, y, z), mass kg, sliding friction mu. The need/falling
# levels follow from mu (need_level / break_level): mu 0.015-0.02 needs ~3 (the probe already lands it), 0.05-0.08 ~5-7,
# 0.15-0.2 ~10, 0.35-0.45 ~14, 0.6-1.0 ~20; each falls off at about twice its need. Every range is solvable at its worst
# corner (some level in FORCES lands it with 1.2 L below its falling level; checked in scripts/test_task_push.py).
FAMILIES = [
    _fam("ice_puck", 1, (0.80, 0.92, 0.98), (0.030, 0.030, 0.010), (0.10, 0.15), (0.020, 0.030)),     # needs 3-5
    _fam("soap_bar", 0, (0.95, 0.80, 0.85), (0.035, 0.022, 0.012), (0.08, 0.12), (0.050, 0.080)),     # needs 5-7
    _fam("plastic_lid", 1, (0.20, 0.55, 0.95), (0.035, 0.035, 0.006), (0.02, 0.04), (0.10, 0.13)),    # needs 7-10
    _fam("steel_puck", 1, (0.62, 0.64, 0.68), (0.028, 0.028, 0.010), (0.40, 0.55), (0.15, 0.20)),     # needs 10
    _fam("wood_puck", 1, (0.72, 0.52, 0.30), (0.032, 0.032, 0.012), (0.08, 0.12), (0.35, 0.45)),      # needs 14
    # LOOK-ALIKES with OPPOSITE needs (identical shape, colour and size ranges): the dry rubber puck needs 20; its wet twin
    # glides on a film of water, lands at 3 and goes off the edge at ~5 — the push the dry one needs sends it to the floor
    _fam("rubber_dry", 1, (0.12, 0.12, 0.14), (0.030, 0.030, 0.011), (0.12, 0.16), (0.80, 1.00)),
    _fam("rubber_wet", 1, (0.12, 0.12, 0.14), (0.030, 0.030, 0.011), (0.12, 0.16), (0.015, 0.020)),
]
LOOKALIKE = ("rubber_dry", "rubber_wet")
# never seen in development: new looks that act like a known kind (analogy by essence)
NOVEL = [
    _fam("glass_coaster", 1, (0.70, 0.95, 0.80), (0.036, 0.036, 0.004), (0.06, 0.09), (0.040, 0.060)),   # like soap
    _fam("cork_mat", 0, (0.85, 0.68, 0.45), (0.040, 0.040, 0.005), (0.02, 0.04), (0.55, 0.70)),          # like rubber
    _fam("brass_weight", 0, (0.85, 0.70, 0.25), (0.022, 0.022, 0.015), (0.50, 0.70), (0.25, 0.30)),      # like steel/wood
]


def change(obj):
    """The changed world: the table got wet/polished under steel and wooden pucks (they look the same). Their friction
    drops to x0.4, the needed level drops, and pushing as before now overshoots and sends them off the edge."""
    if obj.family in ("steel_puck", "wood_puck"):
        obj.friction *= 0.4
        obj.family = obj.family + "_wet"
        obj.break_force = break_level(obj.friction)
    return obj


# A POLISHED TABLE (OBS 5.80): the whole table was polished, so EVERY puck slides further (friction x0.4) and pushing it
# as usual sends it off the edge — irreversible — while a gentle test push feels the slickness (the puck decelerates
# less). The wet rubber puck is spared: it already rides on a film of water, and polished it would be unsolvable (0/30).
# Six of the seven kinds change; every changed puck stays solvable (30/30 per kind); at the usual level 15-30 of 30 fall.
POLISH = 0.4
POLISH_SPARED = ("rubber_wet",)


def polished_table(obj):
    if obj.family not in POLISH_SPARED and not obj.family.endswith("_polished"):
        obj.friction *= POLISH
        obj.family = obj.family + "_polished"
        obj.break_force = break_level(obj.friction)
    return obj


TASK = Task("push", FAMILIES, LOOKALIKE, NOVEL, PushEnv, change,
            "push a puck into the far zone without pushing it off the table: hidden friction; falling off = irreversible",
            change_all=polished_table)
