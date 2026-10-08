"""MU-Bench suite, task DRAWER (OBS 5.65): pull a drawer open by its handle without snapping the handle.

A cabinet stands fixed on the table; its drawer rides a horizontal SLIDE joint. Vision gets the drawer front (the pull's
shape: 0 bar pull, 1 round knob; the front's colour; the front's half-extents). Hidden:
  stuck-ness  the runners' dry static friction (MuJoCo joint `frictionloss`), in action-level units (1 level = 1 N of
              pull): ObjectSpec.friction. Below it the drawer does not budge; above it, it slides.
  mass, drag  the drawer with its contents (ObjectSpec.mass, kg) and the runners' viscous drag (extra['damping'], N s/m)
  handle      the strength of the handle (ObjectSpec.break_force, level units; inf = unbreakable)
An ATTEMPT at level L (the action's scale is the grasp task's: FORCES = 3, 5, 7, 10, 14, 20, 30): the hand holds the
handle and pulls with a steady L x SCALE N for at most 0.4 s; it stops once the drawer is open 5 cm. The handle takes the
whole pull at once and snaps iff L >= break_force (a threshold in level units, as the grasp task crushes); a snap is
irreversible: the object is lost. (No force ramp: with one, a light drawer flew open before the pull reached the
handle's strength, and a level above the strength did not snap it; the window physics must stay monotone.)
What the robot FEELS (the suite's felt keys):
  lifted   opening / 5 cm, capped at 1 (>= 0.7, i.e. >= 3.5 cm, is success); 0 if the handle snapped
  broke    1 if the handle snapped
  slip     1 - lifted when not broken (the drawer stayed shut)
  peak     L / 100; effort = L x pull time / 100; pain = 0
  heft     the resistance felt, / 10: the dry friction the pull had to overcome (MuJoCo's friction-loss constraint
           force), at most the pull itself. Given always: a drawer that gives reads its stuck-ness (the same at any level
           that opens it); one that holds reads the whole pull ("at least this stuck"). load = heft.
  airborne 1 if this level opened the drawer (the probe's "the gentlest level already suffices")
The PROBE is a test tug at level 3, after which the drawer is pushed back closed (the object is not finished): smooth
drawers open (airborne 1, heft = their stuck-ness / 10), stuck ones hold (airborne 0, heft 0.3). No handle snaps at 3.
`speed` and `lift` are accepted for the suite's common call signature (attempt(F, 0.3), probe/attempt(**PROBE)); a pull
has no speed or height parameter here.
"""
from __future__ import annotations

import numpy as np
import mujoco

from step1.mubench.tasks import Task
from step1.mubench.env import Family, ObjectSpec, sample_object  # noqa: F401  (sample_object: the suite's sampler)
from step1.mubench.mu2 import FORCES, SUCCESS_LIFT

DT = 0.002          # s, physics step
T_PULL = 0.40       # s, the longest pull of one attempt
OPEN = 0.05         # m, open 5 cm = fully open (lifted = 1); success = lifted >= 0.7
SCALE = 1.0         # N of pull per action level
MARGIN = 1.2        # the oracle's break margin (as in the grasp task)
PROBE_LEVEL = 3.0
INF = np.inf

XML = f"""
<mujoco model="mubench_drawer">
  <option timestep="{DT}" gravity="0 0 -9.81"><flag contact="disable"/></option>
  <worldbody>
    <light pos="-0.6 -0.4 1.6" dir="0.4 0.25 -1"/>
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.8 0.8 0.8 1"/>
    <geom name="table" type="box" pos="0 0 0.2" size="0.4 0.4 0.2" rgba="0.6 0.45 0.3 1"/>
    <geom name="cabinet" type="box" pos="0.15 0 0.5" size="0.15 0.23 0.1" rgba="0.40 0.34 0.28 1"/>
    <body name="drawer" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      <joint name="slide" type="slide" axis="-1 0 0" range="0 0.3" limited="true" damping="2" frictionloss="1"
             solreffriction="0.01 1" solimpfriction="0.98 0.99 0.001"/>
      <geom name="front" type="box" pos="-0.01 0 0" size="0.01 0.2 0.07" rgba="0.8 0.7 0.5 1"/>
      <geom name="tray" type="box" pos="0.12 0 0" size="0.12 0.19 0.056" rgba="0.6 0.5 0.4 1"/>
      <geom name="bar" type="box" pos="-0.04 0 0" size="0.006 0.05 0.006" rgba="0.42 0.42 0.45 1"/>
      <geom name="knob" type="cylinder" pos="-0.03 0 0" quat="0.7071068 0 0.7071068 0" size="0.012 0.012"
            rgba="0.42 0.42 0.45 1"/>
      <geom name="palm" type="box" pos="-0.09 0 0" size="0.01 0.035 0.03" rgba="0.2 0.2 0.25 1"/>
      <geom name="f_up" type="box" pos="-0.06 0 0.016" size="0.025 0.012 0.004" rgba="0.3 0.3 0.35 1"/>
      <geom name="f_dn" type="box" pos="-0.06 0 -0.016" size="0.025 0.012 0.004" rgba="0.3 0.3 0.35 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="pull" joint="slide" gear="1" ctrllimited="true" ctrlrange="0 60"/>
  </actuator>
</mujoco>
"""

# ---- families -------------------------------------------------------------------------------------------------------
# Family(name, shape 0 bar pull / 1 round knob, front colour, front half-extents (thickness, width, height),
#        mass kg, stuck-ness = dry friction in levels, handle strength in levels, extra: runner drag N s/m).
# The level that opens a drawer is its stuck-ness + 0.02-2.2 (more for heavy, draggy drawers: the mass and drag to cover
# 3.5 cm within the pull). Every range below is solvable at its worst corner (some level in FORCES opens it with
# 1.2 L < handle strength); smooth families need <= 2.4 (the probe opens them), the others >= 3.1 (it does not).
FAMILIES = [
    Family("kitchen_drawer", 0, (0.86, 0.72, 0.48), (0.010, 0.20, 0.07), (1.2, 2.0), (3.0, 4.8), (INF, INF),
           extra={"damping": (2.0, 3.0)}),                       # medium (opens at 5-7), robust
    Family("filing_cabinet", 0, (0.55, 0.58, 0.60), (0.010, 0.19, 0.13), (2.5, 4.0), (7.0, 10.5), (INF, INF),
           extra={"damping": (3.0, 5.0)}),                       # stiff and heavy (10-14), robust steel
    Family("jewelry_box", 1, (0.45, 0.10, 0.22), (0.006, 0.07, 0.025), (0.08, 0.20), (0.3, 1.0), (5.0, 7.0),
           extra={"damping": (0.3, 0.8)}),                       # smooth (3), a flimsy knob that snaps at 5-7
    Family("old_dresser", 0, (0.36, 0.22, 0.12), (0.012, 0.28, 0.09), (2.0, 3.5), (14.0, 21.0), (INF, INF),
           extra={"damping": (4.0, 7.0)}),                       # stuck (20-30), robust
    Family("bathroom_vanity", 1, (0.95, 0.95, 0.93), (0.010, 0.17, 0.05), (0.6, 1.0), (2.8, 4.0), (INF, INF),
           extra={"damping": (1.5, 2.5)}),                       # light, opens at 5, robust chrome knob
    # LOOK-ALIKES with OPPOSITE needs (identical shape, colour and size ranges): the stuck antique needs 14-20 and has
    # a solid iron knob; its twin slides at 3 but its cracked porcelain knob snaps at ~7.
    Family("antique_stuck", 1, (0.52, 0.22, 0.12), (0.012, 0.14, 0.06), (1.2, 2.0), (11.0, 17.0), (INF, INF),
           extra={"damping": (2.0, 4.0)}),
    Family("antique_smooth", 1, (0.52, 0.22, 0.12), (0.012, 0.14, 0.06), (1.2, 2.0), (0.4, 1.2), (6.0, 8.0),
           extra={"damping": (2.0, 4.0)}),
]
LOOKALIKE = ("antique_stuck", "antique_smooth")
# never seen in development: new looks that act like a known kind (analogy by essence)
NOVEL = [
    Family("dollhouse_drawer", 1, (0.96, 0.72, 0.82), (0.004, 0.045, 0.016), (0.03, 0.08), (0.2, 0.8), (4.5, 6.5),
           extra={"damping": (0.1, 0.4)}),                       # like the jewelry box: smooth and fragile
    Family("safe_deposit", 0, (0.22, 0.30, 0.38), (0.010, 0.08, 0.045), (2.5, 4.0), (14.0, 21.0), (INF, INF),
           extra={"damping": (4.0, 7.0)}),                       # like the old dresser: stuck and robust
    Family("freezer_drawer", 0, (0.78, 0.88, 0.95), (0.012, 0.24, 0.10), (2.0, 3.5), (7.0, 10.5), (INF, INF),
           extra={"damping": (3.0, 5.0)}),                       # like the filing cabinet (the seal sucks it shut)
]

SWOLLEN = ("kitchen_drawer", "bathroom_vanity")
SWELL = 2.3                         # x stuck-ness: the level that opens the drawer about doubles


def change(o: ObjectSpec) -> ObjectSpec:
    """The changed world: humidity swelled the wood of two known families (same look): their needed pull about doubles.
    Both have robust handles, so they stay solvable."""
    if o.family in SWOLLEN:
        o.friction *= SWELL
        o.family = o.family + "_swollen"
    return o


class DrawerEnv:
    """One cabinet on a table. reset(obj) fits a drawer; attempt(level) pulls its handle and returns the felt signature."""

    FELT = ("lifted", "broke", "slip", "peak", "pain", "effort", "heft", "load", "airborne", "heft_bound")

    def __init__(self, seed: int = 0):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.gid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
                    for n in ("cabinet", "front", "tray", "bar", "knob", "palm", "f_up", "f_dn")}
        self.bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "drawer")
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "slide")
        self.qadr, self.dof = int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid])
        self.rng = np.random.default_rng(seed)
        self.obj = None
        self.snapped = False
        self._oracle = self._need = None

    # ------------------------------------------------------------------ placing a drawer
    def reset(self, obj: ObjectSpec):
        m, g = self.model, self.gid
        sx, sy, sz = (float(v) for v in obj.size)
        hz = sz + 0.03                                                   # the cabinet: a 3 cm frame around the drawer
        m.geom_size[g["cabinet"]] = [0.15, sy + 0.03, hz]
        m.geom_pos[g["cabinet"]] = [0.15, 0.0, 0.4 + hz]
        m.body_pos[self.bid] = [0.0, 0.0, 0.4 + hz]
        m.geom_size[g["front"]] = [sx, sy, sz]
        m.geom_pos[g["front"]] = [-sx, 0.0, 0.0]
        m.geom_rgba[g["front"]] = np.concatenate([obj.rgb, [1.0]])
        m.geom_size[g["tray"]] = [0.12, max(sy - 0.01, 0.005), 0.8 * sz]
        m.geom_rgba[g["tray"]] = np.concatenate([0.75 * np.asarray(obj.rgb), [1.0]])
        hh = 0.006 if obj.shape == 0 else float(np.clip(0.35 * sz, 0.006, 0.02))   # handle half-height
        m.geom_size[g["bar"]] = [0.006, float(np.clip(0.5 * sy, 0.015, 0.07)), 0.006]
        m.geom_pos[g["bar"]] = [-2 * sx - 0.02, 0.0, 0.0]
        m.geom_size[g["knob"]] = [hh, 0.012, 0.0]
        m.geom_pos[g["knob"]] = [-2 * sx - 0.012, 0.0, 0.0]
        m.geom_rgba[g["bar"], 3] = 1.0 if obj.shape == 0 else 0.0
        m.geom_rgba[g["knob"], 3] = 1.0 if obj.shape == 1 else 0.0
        m.geom_pos[g["palm"]] = [-2 * sx - 0.075, 0.0, 0.0]
        m.geom_pos[g["f_up"]] = [-2 * sx - 0.04, 0.0, hh + 0.005]
        m.geom_pos[g["f_dn"]] = [-2 * sx - 0.04, 0.0, -hh - 0.005]
        # hidden physics
        m.body_mass[self.bid] = obj.mass
        m.body_inertia[self.bid] = obj.mass * np.array([sy * sy + sz * sz, 0.0144 + sz * sz, 0.0144 + sy * sy]) / 3
        m.dof_frictionloss[self.dof] = obj.friction * SCALE
        m.dof_damping[self.dof] = float(obj.extra.get("damping", 2.0))
        mujoco.mj_setConst(m, self.data)
        self.obj, self.snapped, self._oracle, self._need = obj, False, None, None
        self._close()
        return obj.appearance()

    def _close(self):
        """The drawer shut and at rest (also: pushed back closed after the probe's test tug)."""
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------ the pull
    def _pull(self, level: float, breakable: bool = True):
        """Pull the handle with a steady level x SCALE N from shut until the drawer is open OPEN, the handle snaps (in
        the first instant, iff level >= its strength), or T_PULL ends.
        Returns (opening m, pull time s, peak resistance felt in levels, snapped)."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        snapped = breakable and level >= self.obj.break_force
        q = d.qpos
        d.ctrl[0] = level * SCALE
        res = t = 0.0
        for _ in range(1 if snapped else int(round(T_PULL / DT))):      # a snapping handle bears the pull one step
            mujoco.mj_step(m, d)
            t += DT
            if d.nefc:                                                   # row 0: the runners' dry friction
                r = abs(float(d.efc_force[0]))
                if r > res:
                    res = r
            if q[self.qadr] >= OPEN:
                break
        d.ctrl[0] = 0.0
        return max(float(q[self.qadr]), 0.0), t, min(res / SCALE, level), snapped

    @staticmethod
    def _lifted(x: float) -> float:
        return float(min(1.0, x / OPEN))

    def attempt(self, force: float, speed: float = 0.3, lift: float = 0.15):
        """One pull at action level `force` (N / SCALE). Returns the felt signature (dict of floats)."""
        level = float(np.clip(force, 0.0, 60.0))
        if self.snapped:                                                 # the handle is gone: nothing to pull on
            x, t, res, snapped = 0.0, 0.0, 0.0, True
        else:
            x, t, res, snapped = self._pull(level)
        if snapped and not self.snapped:
            self.snapped = True
            self.model.geom_rgba[self.gid["bar"], 3] *= 0.25                 # the snapped handle, for the camera
            self.model.geom_rgba[self.gid["knob"], 3] *= 0.25
        lifted = 0.0 if snapped else self._lifted(x)
        heft = res / 10.0
        bound = float(not snapped and res >= 0.999 * level)                    # it held fast: the reading is "at least this"
        return dict(heft_bound=bound, lifted=lifted, broke=float(snapped), slip=0.0 if snapped else 1.0 - lifted, peak=level / 100.0,
                    pain=0.0, effort=level * t / 100.0, heft=heft, load=heft,
                    airborne=float(lifted >= SUCCESS_LIFT and not snapped))

    def probe(self, force: float = PROBE_LEVEL, speed: float = 0.1, lift: float = 0.03):
        """The gentle test version: a tug at the gentlest level, then the drawer is pushed back closed (the object is not
        finished). airborne = 1 if this tug already opened it; heft = the resistance felt."""
        felt = self.attempt(force, speed, lift)
        if not self.snapped:
            self._close()
        return felt

    # ------------------------------------------------------------------ the oracle's knowledge
    def opens_at(self, level: float) -> bool:
        """Would a pull at `level` open the current drawer (ignoring the handle)? Simulated; leaves the drawer shut."""
        x = self._pull(level, breakable=False)[0]
        self._close()
        return self._lifted(x) >= SUCCESS_LIFT

    def need_level(self, tol: float = 0.01) -> float:
        """The gentlest continuous level that opens the drawer (ignoring the handle), by bisection on the simulation."""
        lo, hi = 0.0, 60.0
        if not self.opens_at(hi):
            return INF
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if self.opens_at(mid) else (mid, hi)
        return hi

    def need(self) -> float:
        """The current drawer's need level (as the other suite tasks name it), cached per reset."""
        if self._need is None:
            self._need = self.need_level()
        return self._need

    def oracle_force(self) -> float:
        """The gentlest level in FORCES that opens the drawer without snapping the handle (margin x1.2), simulated."""
        if self._oracle is None:
            safe = [float(L) for L in FORCES if L * MARGIN < self.obj.break_force]
            ok = next((L for L in safe if self.opens_at(L)), None)
            self._oracle = ok if ok is not None else (safe[-1] if safe else float(FORCES[0]))
        return self._oracle

    def breaks_at(self, F: float) -> bool:
        return F * MARGIN >= self.obj.break_force


TASK = Task("drawer", FAMILIES, LOOKALIKE, NOVEL, DrawerEnv, change,
            "pull a drawer open without snapping the handle: hidden stuck-ness and handle strength; snap = irreversible")
