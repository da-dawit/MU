"""MU-Bench suite, task TWIST (OBS 5.65): open a jar's screw lid by twisting it, without cracking the jar.

A jar stands fixed on the table; its lid sits on a HINGE joint about the vertical axis. Vision gets the jar (shape 1 round
jar / 0 square tin, colour, half-extents). Hidden:
  tightness   the lid's dry static friction torque (MuJoCo joint `frictionloss`), in action-level units (1 level =
              SCALE N m of torque): ObjectSpec.friction. Below it the lid does not turn; above it, it turns.
  inertia     the lid (ObjectSpec.mass kg, with its size) and the thread's viscous drag (extra['damping'])
  fragility   the torque at which the glass cracks or the thread strips (ObjectSpec.break_force, level units;
              inf = unbreakable)
An ATTEMPT at level L (the action's scale is the grasp task's: FORCES = 3, 5, 7, 10, 14, 20, 30): the hand grips the lid
and twists with a steady torque L x SCALE for at most T_TWIST s; it stops once the lid has turned OPEN (60 degrees: it is
loose). The jar takes the whole torque at once and cracks iff L >= break_force (a threshold in level units, as the grasp
task crushes and the drawer's handle snaps); a crack is irreversible: the object is lost.
What the robot FEELS (the suite's felt keys):
  lifted   turned angle / 60 degrees, capped at 1 (>= 0.7 is success: the lid is loose); 0 if the jar cracked
  broke    1 if the jar cracked
  slip     1 - lifted when not broken (the lid stayed tight)
  peak     L / 100; effort = L x twist time / 100; pain = 0
  heft     the resistance felt, / 10: the static friction torque the twist had to overcome (MuJoCo's friction-loss
           constraint force), at most the applied torque. A lid that turns reads its own tightness; one that holds reads
           the whole twist ("at least this tight"). load = heft.
  airborne 1 if this level loosened the lid (the probe's "the gentlest level already suffices")
The PROBE is a test twist at level 3, after which the lid is screwed back (the object is not finished).
"""
from __future__ import annotations

import numpy as np
import mujoco

from step1.mubench.tasks import Task
from step1.mubench.env import Family, ObjectSpec, sample_object  # noqa: F401
from step1.mubench.mu2 import FORCES, SUCCESS_LIFT

DT = 0.002          # s, physics step
T_TWIST = 0.40      # s, the longest twist of one attempt
OPEN = np.pi / 3    # rad: 60 degrees = loose (lifted = 1)
SCALE = 0.01        # N m of torque per action level (3 -> 0.03 N m, 30 -> 0.3 N m)
MARGIN = 1.2
PROBE_LEVEL = 3.0
INF = np.inf

XML = f"""
<mujoco model="mubench_twist">
  <option timestep="{DT}" gravity="0 0 -9.81"><flag contact="disable"/></option>
  <worldbody>
    <light pos="-0.4 -0.4 1.6" dir="0.3 0.3 -1"/>
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.8 0.8 0.8 1"/>
    <geom name="table" type="box" pos="0 0 0.2" size="0.4 0.4 0.2" rgba="0.6 0.45 0.3 1"/>
    <geom name="jar" type="cylinder" pos="0 0 0.45" size="0.03 0.05" rgba="0.6 0.75 0.9 1"/>
    <body name="lid" pos="0 0 0.505">
      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 2e-5"/>
      <joint name="hinge" type="hinge" axis="0 0 1" damping="0.002" frictionloss="0.05" armature="0.0015"
             solreffriction="0.005 1" solimpfriction="0.999 0.9999 0.001"/>
      <geom name="lidg" type="cylinder" size="0.032 0.006" rgba="0.85 0.85 0.85 1"/>
      <geom name="mark" type="box" pos="0.025 0 0.007" size="0.006 0.002 0.001" rgba="0.1 0.1 0.1 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="twist" joint="hinge" gear="1" ctrllimited="true" ctrlrange="0 1"/>
  </actuator>
</mujoco>
"""

# ---- families -------------------------------------------------------------------------------------------------------
# Family(name, shape 1 round jar / 0 square tin, colour, half-extents (r, r, half-height), lid mass kg,
#        tightness in levels, fragility in levels, extra: thread drag N m s).
# The level that loosens a lid is its tightness + ~1.6-2 (the wrist's and lid's inertia and the thread's drag, to turn
# 60 degrees within the twist; the hinge carries the gripping wrist's inertia as armature, so the hidden tightness, not a
# creep of MuJoCo's soft dry friction, decides). Every range is solvable at its worst corner (checked in
# scripts/test_task_twist.py); loose families (tightness <= 0.9) open at the probe's level 3, the others need more.
FAMILIES = [
    Family("jam_jar", 1, (0.85, 0.20, 0.35), (0.032, 0.032, 0.045), (0.02, 0.04), (5.5, 8.0), (14.0, 20.0),
           extra={"damping": (0.002, 0.004)}),                   # medium (7-10), glass cracks at 14-20
    Family("plastic_tub", 1, (0.95, 0.95, 0.90), (0.045, 0.045, 0.035), (0.01, 0.02), (0.2, 0.9), (INF, INF),
           extra={"damping": (0.001, 0.002)}),                   # loose (3), unbreakable
    Family("spice_jar", 1, (0.55, 0.35, 0.15), (0.020, 0.020, 0.040), (0.01, 0.02), (2.0, 2.8), (7.0, 10.0),
           extra={"damping": (0.001, 0.002)}),                   # nearly loose (3-5), thin glass cracks at 7-10
    Family("medicine_bottle", 1, (0.95, 0.60, 0.15), (0.022, 0.022, 0.040), (0.01, 0.02), (8.0, 11.0), (INF, INF),
           extra={"damping": (0.002, 0.003)}),                   # child-proof: tight (10-14), robust plastic
    Family("cookie_tin", 0, (0.20, 0.35, 0.65), (0.050, 0.050, 0.030), (0.04, 0.07), (11.0, 16.0), (INF, INF),
           extra={"damping": (0.003, 0.005)}),                   # tight (14-20), robust steel
    # LOOK-ALIKES with OPPOSITE needs (identical shape, colour and size ranges): the factory-SEALED jar needs 14-20 and
    # is thick glass; the already-OPENED jar of the same brand turns at 3 but its thin glass cracks at ~7
    Family("sealed_jar", 1, (0.70, 0.80, 0.55), (0.034, 0.034, 0.050), (0.03, 0.05), (12.0, 16.0), (45.0, 60.0),
           extra={"damping": (0.002, 0.004)}),
    Family("opened_jar", 1, (0.70, 0.80, 0.55), (0.034, 0.034, 0.050), (0.03, 0.05), (0.2, 0.8), (6.0, 8.0),
           extra={"damping": (0.002, 0.004)}),
]
LOOKALIKE = ("sealed_jar", "opened_jar")
NOVEL = [
    Family("perfume_bottle", 0, (0.85, 0.75, 0.95), (0.018, 0.018, 0.035), (0.01, 0.02), (0.1, 0.7), (4.5, 6.5),
           extra={"damping": (0.0005, 0.001)}),                  # like the opened jar: loose and fragile
    Family("paint_can", 1, (0.75, 0.75, 0.78), (0.055, 0.055, 0.060), (0.05, 0.08), (12.0, 16.0), (INF, INF),
           extra={"damping": (0.003, 0.005)}),                   # like the cookie tin: tight and robust
    Family("honey_jar", 1, (0.95, 0.75, 0.20), (0.035, 0.035, 0.040), (0.02, 0.04), (5.5, 8.0), (14.0, 20.0),
           extra={"damping": (0.004, 0.006)}),                   # like the jam jar
]

STICKY = ("plastic_tub", "medicine_bottle")
STICK = 2.2                          # x tightness: dried sugar on the thread; the level that opens it about doubles


def change(o: ObjectSpec) -> ObjectSpec:
    """The changed world: dried sugar has glued the threads of two known families (same look): their tightness about
    doubles. Both are unbreakable, so they stay solvable."""
    if o.family in STICKY:
        o.friction = max(o.friction * STICK, o.friction + 2.5)          # a loose tub becomes clearly stuck
        o.family = o.family + "_sticky"
    return o


class TwistEnv:
    """One jar on a table. reset(obj) fits a jar and lid; attempt(level) twists the lid and returns the felt signature."""

    FELT = ("lifted", "broke", "slip", "peak", "pain", "effort", "heft", "load", "airborne", "heft_bound")

    def __init__(self, seed: int = 0):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.gid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("jar", "lidg", "mark")}
        self.bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "lid")
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "hinge")
        self.qadr, self.dof = int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid])
        self.rng = np.random.default_rng(seed)
        self.obj = None
        self.cracked = False
        self._oracle = self._need = None

    def reset(self, obj: ObjectSpec):
        m, g = self.model, self.gid
        r, _, h = (float(v) for v in obj.size)
        m.geom_type[g["jar"]] = mujoco.mjtGeom.mjGEOM_CYLINDER if obj.shape == 1 else mujoco.mjtGeom.mjGEOM_BOX
        m.geom_size[g["jar"]] = [r, h, 0.0] if obj.shape == 1 else [r, r, h]
        m.geom_pos[g["jar"]] = [0.0, 0.0, 0.4 + h]
        m.geom_rgba[g["jar"]] = np.concatenate([obj.rgb, [1.0]])
        m.body_pos[self.bid] = [0.0, 0.0, 0.4 + 2 * h + 0.006]
        m.geom_size[g["lidg"]] = [r + 0.002, 0.006, 0.0]
        m.geom_pos[g["mark"]] = [0.8 * r, 0.0, 0.007]
        # hidden physics
        m.body_mass[self.bid] = obj.mass
        izz = 0.5 * obj.mass * (r + 0.002) ** 2
        m.body_inertia[self.bid] = [0.5 * izz + 1e-7, 0.5 * izz + 1e-7, izz + 1e-7]
        m.dof_frictionloss[self.dof] = obj.friction * SCALE
        m.dof_damping[self.dof] = float(obj.extra.get("damping", 0.002))
        mujoco.mj_setConst(m, self.data)
        self.obj, self.cracked, self._oracle, self._need = obj, False, None, None
        self._close()
        return obj.appearance()

    def _close(self):
        """The lid screwed shut and at rest (also: screwed back after the probe's test twist)."""
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def _twist(self, level: float, breakable: bool = True):
        """Twist with a steady level x SCALE N m until the lid has turned OPEN, the jar cracks (in the first instant,
        iff level >= its fragility), or T_TWIST ends. Returns (angle rad, twist time s, resistance felt in levels,
        cracked)."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        cracked = breakable and level >= self.obj.break_force
        q = d.qpos
        d.ctrl[0] = level * SCALE
        res = t = 0.0
        for _ in range(1 if cracked else int(round(T_TWIST / DT))):
            mujoco.mj_step(m, d)
            t += DT
            if d.nefc:                                                   # row 0: the thread's dry friction
                r = abs(float(d.efc_force[0]))
                if r > res:
                    res = r
            if q[self.qadr] >= OPEN:
                break
        d.ctrl[0] = 0.0
        return max(float(q[self.qadr]), 0.0), t, min(res / SCALE, level), cracked

    @staticmethod
    def _lifted(a: float) -> float:
        return float(min(1.0, a / OPEN))

    def attempt(self, force: float, speed: float = 0.3, lift: float = 0.15):
        """One twist at action level `force` (N m / SCALE). Returns the felt signature (dict of floats)."""
        level = float(np.clip(force, 0.0, 100.0))
        if self.cracked:                                                 # the jar is broken: nothing left to open
            a, t, res, cracked = 0.0, 0.0, 0.0, True
        else:
            a, t, res, cracked = self._twist(level)
        if cracked and not self.cracked:
            self.cracked = True
            self.model.geom_rgba[self.gid["jar"], 3] = 0.35                  # the cracked jar, for the camera
        lifted = 0.0 if cracked else self._lifted(a)
        heft = res / 10.0
        bound = float(not cracked and res >= 0.999 * level)                    # it held fast: the reading is "at least this"
        return dict(heft_bound=bound, lifted=lifted, broke=float(cracked), slip=0.0 if cracked else 1.0 - lifted, peak=level / 100.0,
                    pain=0.0, effort=level * t / 100.0, heft=heft, load=heft,
                    airborne=float(lifted >= SUCCESS_LIFT and not cracked))

    def probe(self, force: float = PROBE_LEVEL, speed: float = 0.1, lift: float = 0.03):
        """The gentle test twist at the gentlest level, then the lid is screwed back (the object is not finished)."""
        felt = self.attempt(force, speed, lift)
        if not self.cracked:
            self._close()
        return felt

    def opens_at(self, level: float) -> bool:
        a = self._twist(level, breakable=False)[0]
        self._close()
        return self._lifted(a) >= SUCCESS_LIFT

    def need_level(self, tol: float = 0.01) -> float:
        lo, hi = 0.0, 100.0
        if not self.opens_at(hi):
            return INF
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if self.opens_at(mid) else (mid, hi)
        return hi

    def need(self) -> float:
        if self._need is None:
            self._need = self.need_level()
        return self._need

    def oracle_force(self) -> float:
        """The gentlest level in FORCES that loosens the lid without cracking the jar (margin x1.2), simulated."""
        if self._oracle is None:
            safe = [float(L) for L in FORCES if L * MARGIN < self.obj.break_force]
            ok = next((L for L in safe if self.opens_at(L)), None)
            self._oracle = ok if ok is not None else (safe[-1] if safe else float(FORCES[0]))
        return self._oracle

    def breaks_at(self, F: float) -> bool:
        return F * MARGIN >= self.obj.break_force


TASK = Task("twist", FAMILIES, LOOKALIKE, NOVEL, TwistEnv, change,
            "twist a lid open without cracking the jar: hidden tightness and fragility; crack = irreversible")
