"""MU-Bench suite, task PRESS (OBS 5.65): press a spring-loaded button down until it clicks, without cracking it.

A button sits in a panel on the table. Its cap rides a vertical SLIDE joint on a spring (MuJoCo joint `stiffness` = the
hidden stiffness k, with damping) and clicks at its click depth. Past that depth the dome collapses, as in a real
tactile switch: the spring's resistance drops by SNAP x the click force and the cap snaps down to its bottom stop. A
fingertip on its own vertical slide, pushed by a force motor, presses the cap through a real (frictionless) contact.
Vision gets the cap: shape 0 box / 1 round, colour, half-extents. Hidden:
  stiffness  extra['stiffness'] (N/mm) and the click depth extra['click'] (mm). The force that clicks it is
             need = stiffness x click, in N = action levels (1 level = LEVEL_N = 1 N of press).
  fragility  ObjectSpec.break_force (level units; inf = unbreakable). The cap or its glass panel cracks the moment the
             press reaches it, i.e. iff level >= break_force (a threshold in level units, as the grasp task crushes). A
             crack is irreversible: the object is lost.
  mass       the cap's moving mass (kg, ObjectSpec.mass). ObjectSpec.friction is unused: the press is vertical and
             frictionless.
An ATTEMPT at level L:
  1. the fingertip rests on the cap and touches it lightly (TOUCH_N for T_TOUCH): it feels how much the button gives;
  2. it presses with L x LEVEL_N N, ramped (no jerk), and holds T_HOLD;
  3. it lets go and the cap springs back.
Success = the cap reached its click depth.
What the robot FEELS (the suite's felt keys):
  lifted    1 if it clicked; else CLICK_LIFT x (deepest press / click depth), which stays below 0.6 (>= 0.7 is success);
            0 if it cracked
  broke     1 if it cracked
  slip      1 - lifted when not broken (pressed but no click)
  peak      L / 100; effort = the press impulse / 100 (~ L x press time / 100); pain = 0
  heft      the felt stiffness: the light touch's force over the depth the button gave, in N/mm, x HEFT_PER_NMM.
            Given ALWAYS (the touch comes first, also before a crack) and the same at every level. It rises with
            stiffness, as weight does in the grasp task (a firm button reads high, a soft one low), so the MU agents'
            "a low reading means the gentle action works" holds here too. Soft buttons read ~0.1-0.35, medium ones
            ~0.7-1.1, stiff ones ~1.2-1.8. load = heft.
  airborne  1 if this press clicked it (the probe's "the gentlest level already suffices")
The PROBE is the same press at level 3, ramped more slowly, then released (the object is not finished). Soft buttons
click (airborne 1). No button cracks at 3 (every break level is >= 4.5).
`speed` sets how fast the press ramps up (0.03 / speed s, clipped to 0.05-0.4 s: 0.1 s for attempts, 0.3 s for the
probe). The cap is overdamped, so the ramp speed does not change what clicks. `lift` is accepted for the suite's common
call signature (attempt(F, 0.3), attempt(**PROBE)) and is unused: a press has no lift.
"""
from __future__ import annotations

import numpy as np
import mujoco

from step1.mubench.tasks import Task
from step1.mubench.env import Family, ObjectSpec, sample_object  # noqa: F401  (sample_object: the suite's sampler)
from step1.mubench.mu2 import FORCES, SUCCESS_LIFT

DT = 0.002            # s, physics step
LEVEL_N = 1.0         # N of press per action level
TOUCH_N = 0.2         # N, the light touch before every press (the softest button clicks at 0.44 N)
T_TOUCH = 0.14        # s, the touch: ramped over T_TOUCH_RAMP, then still (the felt stiffness is read at its end)
T_TOUCH_RAMP = 0.03
T_HOLD = 0.15         # s, the press held at full force
T_RELEASE = 0.05      # s, the finger lets go
CLICK_LIFT = 0.6      # lifted below the click = 0.6 x depth / click depth (< SUCCESS_LIFT): only a click is success
SNAP = 0.45           # the dome's collapse: past the click the resistance drops by 45% of the click force ...
SNAP_W = 0.0002       # m ... within 0.2 mm
OVERTRAVEL = 0.001    # m, from the click to the bottom stop
OMEGA = 220.0         # rad/s: the reflected inertia of the mechanism keeps the button at or below this frequency ...
ARM_MIN = 0.010       # kg ... and is at least 10 g (a 3 g cap under a heavily damped spring made the contact chatter)
ZETA = 1.1            # damping ratio of the finger + cap: slightly overdamped, so the cap never overshoots its depth
M_TIP = 0.02          # kg, the fingertip
C_TIP = 0.5           # N s/m, the finger slide's own damping
R_TIP = 0.006         # m, fingertip radius
GAP = 0.00005         # m, the fingertip starts 50 um above the cap
PAD_H = 0.002         # m, half-thickness of the cap's (invisible) contact pad, flush with the cap's top face
PANEL_TOP = 0.42      # m, the panel's top face (the cap's rest base)
HEFT_PER_NMM = 0.5    # heft per N/mm of felt stiffness
MARGIN = 1.2          # the oracle's break margin (as in the grasp task)
PROBE_LEVEL = 3.0
INF = np.inf

XML = f"""
<mujoco model="mubench_press">
  <option timestep="{DT}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default><geom condim="1" solref="0.004 1" solimp="0.95 0.99 0.001" contype="0" conaffinity="0"/></default>
  <worldbody>
    <light pos="-0.4 -0.3 1.4" dir="0.3 0.2 -1"/>
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.8 0.8 0.8 1"/>
    <geom name="table" type="box" pos="0 0 0.2" size="0.4 0.4 0.2" rgba="0.6 0.45 0.3 1"/>
    <geom name="panel" type="box" pos="0 0 {PANEL_TOP - 0.01}" size="0.07 0.07 0.01" rgba="0.30 0.31 0.34 1"/>
    <body name="cap" pos="0 0 {PANEL_TOP}" gravcomp="1">
      <joint name="capj" type="slide" axis="0 0 -1" limited="true" range="0 0.006" stiffness="1000" springref="0"
             damping="5" solreflimit="0.004 1" solimplimit="0.95 0.99 0.001"/>
      <geom name="capg" type="box" pos="0 0 0.005" size="0.01 0.01 0.005" mass="0.005" rgba="0.8 0.2 0.2 1"/>
      <geom name="pad" type="box" pos="0 0 {0.01 - PAD_H}" size="0.004 0.004 {PAD_H}" mass="0.0001" rgba="0 0 0 0"
            contype="1" conaffinity="1"/>
    </body>
    <body name="finger" pos="0 0 0.45" gravcomp="1">
      <joint name="fj" type="slide" axis="0 0 -1" limited="true" range="-0.03 0.03" damping="{C_TIP}"/>
      <geom name="tip" type="sphere" size="{R_TIP}" mass="{M_TIP}" rgba="0.3 0.3 0.35 1" contype="1" conaffinity="1"/>
      <geom name="shaft" type="capsule" fromto="0 0 {R_TIP} 0 0 0.09" size="0.005" density="0" rgba="0.3 0.3 0.35 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="press" joint="fj" gear="1" ctrllimited="true" ctrlrange="-5 60"/>
  </actuator>
</mujoco>
"""

# ---- families -------------------------------------------------------------------------------------------------------
# Family(name, shape 0 box / 1 round, cap colour, cap half-extents (x, y, z; round caps (r, r, half-height)),
#        cap mass kg, friction (unused), break level, extra: stiffness N/mm, click depth mm).
# The level that clicks a button is the gentlest level in FORCES at or above stiffness x click. Every range below is
# solvable at its worst corner (some level in FORCES clicks it with 1.2 L < break), with >= 2% between the worst need and
# that level. Heft = 0.5 x stiffness, so the "kinds" by feel are soft (0.1-0.35), medium (0.7-1.1) and stiff (1.2-1.8).
FAMILIES = [
    Family("keyboard_key", 0, (0.92, 0.90, 0.84), (0.009, 0.009, 0.004), (0.003, 0.005), (0.5, 0.6), (INF, INF),
           extra={"stiffness": (0.50, 0.70), "click": (3.0, 3.6)}),         # soft: clicks at 3 (1.5-2.5 N), robust
    Family("doorbell", 1, (0.90, 0.72, 0.28), (0.011, 0.011, 0.005), (0.004, 0.007), (0.5, 0.6), (INF, INF),
           extra={"stiffness": (1.4, 2.0), "click": (2.5, 3.2)}),           # medium: 5-7 (3.5-6.4 N), robust brass
    Family("industrial_button", 1, (0.15, 0.60, 0.25), (0.014, 0.014, 0.010), (0.010, 0.016), (0.5, 0.6), (INF, INF),
           extra={"stiffness": (2.4, 3.0), "click": (4.2, 4.6)}),           # stiff: 14 (10.1-13.8 N), robust
    Family("glass_key", 0, (0.60, 0.86, 0.96), (0.015, 0.015, 0.002), (0.004, 0.006), (0.5, 0.6), (5.0, 7.0),
           extra={"stiffness": (0.20, 0.30), "click": (2.2, 2.8)}),         # very soft: 3 (0.4-0.8 N); glass cracks at 5-7
    Family("toy_button", 1, (0.62, 0.25, 0.85), (0.018, 0.018, 0.008), (0.008, 0.012), (0.5, 0.6), (13.0, 16.0),
           extra={"stiffness": (1.6, 2.2), "click": (3.5, 4.2)}),           # medium: 7-10 (5.6-9.2 N); plastic cracks at 13-16
    # LOOK-ALIKES with OPPOSITE needs (identical shape, colour and size ranges): the real emergency stop needs 14-20 and is
    # built to be hit; the display dummy clicks at 3, but its thin shell cracks at ~7.
    Family("estop_real", 1, (0.86, 0.10, 0.10), (0.020, 0.020, 0.012), (0.020, 0.030), (0.5, 0.6), (INF, INF),
           extra={"stiffness": (2.6, 3.4), "click": (5.0, 5.8)}),           # 13.0-19.7 N
    Family("estop_dummy", 1, (0.86, 0.10, 0.10), (0.020, 0.020, 0.012), (0.008, 0.012), (0.5, 0.6), (6.0, 7.5),
           extra={"stiffness": (0.25, 0.40), "click": (5.0, 6.0)}),         # 1.25-2.4 N
]
LOOKALIKE = ("estop_real", "estop_dummy")
# never seen in development: new looks that act like a known kind (analogy by essence)
NOVEL = [
    Family("phone_key", 0, (0.10, 0.10, 0.14), (0.012, 0.020, 0.0015), (0.002, 0.004), (0.5, 0.6), (4.5, 6.0),
           extra={"stiffness": (0.20, 0.30), "click": (2.2, 2.8)}),         # like the glass key: very soft, cracks at 4.5-6
    Family("stapler", 0, (0.20, 0.30, 0.70), (0.014, 0.035, 0.012), (0.040, 0.060), (0.5, 0.6), (INF, INF),
           extra={"stiffness": (2.8, 3.6), "click": (5.5, 6.5)}),           # like the real e-stop: stiff (20-30), robust
    Family("elevator_button", 1, (0.75, 0.76, 0.80), (0.0125, 0.0125, 0.004), (0.005, 0.008), (0.5, 0.6), (INF, INF),
           extra={"stiffness": (1.4, 2.0), "click": (2.5, 3.2)}),           # like the doorbell: medium (5-7), robust
]

def ramp_time(speed: float) -> float:
    """s: how long a press ramps up to full force (0.1 s at the attempts' speed 0.3, 0.3 s at the probe's 0.1)."""
    return float(np.clip(0.03 / max(float(speed), 1e-3), 0.05, 0.4))


COLD = ("doorbell", "industrial_button")
STIFFEN = 2.0                      # x stiffness: the force that clicks it doubles (the click depth stays)


def change(o: ObjectSpec) -> ObjectSpec:
    """The changed world: cold has stiffened the mechanisms of two known families (same look). Their needed press
    doubles: a doorbell needs 10-14 (7.0-12.8 N), an industrial button 30 (20.2-27.6 N). Both are unbreakable, so they
    stay solvable. Unlike the wet grasp objects, the change can be FELT: the touch reads the stiffer spring."""
    if o.family in COLD:
        o.extra = dict(o.extra)
        o.extra["stiffness"] = float(o.extra["stiffness"]) * STIFFEN
        o.family = o.family + "_cold"
    return o


# A COLD ROOM (OBS 5.78): the cold stiffens every metal-spring mechanism at once (x1.4). The plastic toy button is left as
# it is: stiffened, its needed press would crack it (calibrated: x1.3 already leaves 8 of 40 unsolvable), and cold barely
# stiffens a plastic dome. Six of the seven known families change; every changed object stays solvable (40/40 per family).
ROOM_SPARED = ("toy_button",)
ROOM_STIFFEN = 1.4


def cold_room(o: ObjectSpec) -> ObjectSpec:
    if o.family not in ROOM_SPARED and not o.family.endswith("_cold"):
        o.extra = dict(o.extra)
        o.extra["stiffness"] = float(o.extra["stiffness"]) * ROOM_STIFFEN
        o.family = o.family + "_cold"
    return o


class PressEnv:
    """One button in a panel. reset(obj) fits a button; attempt(level) presses it and returns the felt signature."""

    FELT = ("lifted", "broke", "slip", "peak", "pain", "effort", "heft", "load", "airborne")

    def __init__(self, seed: int = 0):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.gid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("capg", "pad", "tip")}
        self.cap_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cap")
        self.fin_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "finger")
        self.cap_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "capj")
        self.qadr, self.dof = int(m.jnt_qposadr[self.cap_jid]), int(m.jnt_dofadr[self.cap_jid])
        self.rng = np.random.default_rng(seed)
        self.obj = None
        self.cracked = False
        self._heft = 0.0
        self._oracle = None

    # ------------------------------------------------------------------ fitting a button
    def reset(self, obj: ObjectSpec):
        m, g = self.model, self.gid
        sx, sy, sz = (float(v) for v in obj.size)
        if obj.shape == 1:                                                   # the visible cap ("round" is looks only)
            m.geom_type[g["capg"]] = mujoco.mjtGeom.mjGEOM_CYLINDER
            m.geom_size[g["capg"]] = [sx, sz, 0.0]
        else:
            m.geom_type[g["capg"]] = mujoco.mjtGeom.mjGEOM_BOX
            m.geom_size[g["capg"]] = [sx, sy, sz]
        m.geom_pos[g["capg"]] = [0.0, 0.0, sz]
        m.geom_rgba[g["capg"]] = np.concatenate([obj.rgb, [1.0]])
        m.geom_pos[g["pad"]] = [0.0, 0.0, 2 * sz - PAD_H]                   # the fingertip meets the cap's top face
        m.body_pos[self.fin_bid] = [0.0, 0.0, PANEL_TOP + 2 * sz + R_TIP + GAP]
        # hidden physics
        self.k = float(obj.extra["stiffness"]) * 1000.0                      # N/m
        self.dc = float(obj.extra["click"]) / 1000.0                         # m
        self.need_n = self.k * self.dc                                       # N: the force at the click (the curve's peak)
        mc = float(obj.mass)
        arm = max(ARM_MIN, self.k / OMEGA ** 2 - M_TIP - mc)                 # the mechanism's reflected inertia
        m.body_mass[self.cap_bid] = mc
        m.jnt_stiffness[self.cap_jid] = self.k
        m.jnt_range[self.cap_jid] = [0.0, self.dc + OVERTRAVEL]
        m.dof_armature[self.dof] = arm
        m.dof_damping[self.dof] = max(0.0, 2 * ZETA * np.sqrt(self.k * (M_TIP + mc + arm)) - C_TIP)
        mujoco.mj_setConst(m, self.data)
        m.qpos_spring[self.qadr] = 0.0                                       # the spring rests with the cap up
        self.obj, self.cracked, self._heft, self._oracle = obj, False, 0.0, None
        self._rest()
        return obj.appearance()

    def _rest(self):
        """The cap up and the fingertip resting just above it (also: the button after a press is released)."""
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------ the press
    def _press(self, level: float, t_ramp: float, breakable: bool = True):
        """Touch, press with level x LEVEL_N N (ramped over t_ramp), hold, let go. Returns (felt stiffness N/m, deepest
        depth m, cracked, press impulse N s)."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        q, ctrl, qfrc = d.qpos, d.ctrl, d.qfrc_applied
        qa, dof, dc, w = self.qadr, self.dof, self.dc, SNAP_W
        snap = SNAP * self.need_n
        F = level * LEVEL_N
        ft = min(TOUCH_N, F)
        # 1. the light touch: how much does it give?
        n_t, n_tr = int(round(T_TOUCH / DT)), int(round(T_TOUCH_RAMP / DT))
        for i in range(n_t):
            ctrl[0] = ft * min(1.0, (i + 1) / n_tr)
            x = q[qa] - dc
            qfrc[dof] = snap * min(1.0, x / w) if x > 0.0 else 0.0           # the dome collapses past the click
            mujoco.mj_step(m, d)
        stiff = ft / max(float(q[qa]), 1e-7)
        # 2. the press: ramp up, hold. A breakable cap cracks the moment the press reaches its break force.
        n_r, n_h = max(1, int(round(t_ramp / DT))), int(round(T_HOLD / DT))
        prof = ft + (F - ft) * np.minimum(1.0, np.arange(1, n_r + n_h + 1) / n_r)
        brk = self.obj.break_force
        i_crack = n_r + n_h
        if breakable and level >= brk:
            i_crack = min(int(np.argmax(prof >= brk * LEVEL_N - 1e-9)), n_r - 1)
        deepest = imp = 0.0
        for i in range(i_crack):
            ctrl[0] = prof[i]
            x = q[qa] - dc
            qfrc[dof] = snap * min(1.0, x / w) if x > 0.0 else 0.0
            mujoco.mj_step(m, d)
            imp += prof[i] * DT
            if q[qa] > deepest:
                deepest = float(q[qa])
        cracked = i_crack < n_r + n_h
        # 3. let go: the finger lifts away and the cap springs back
        for _ in range(int(round(T_RELEASE / DT))):
            ctrl[0] = -0.5
            x = q[qa] - dc
            qfrc[dof] = snap * min(1.0, x / w) if x > 0.0 else 0.0
            mujoco.mj_step(m, d)
        ctrl[0] = 0.0
        return stiff, deepest, cracked, imp

    def attempt(self, force: float, speed: float = 0.3, lift: float = 0.15):
        """One press at action level `force` (N / LEVEL_N). Returns the felt signature (dict of floats)."""
        level = float(np.clip(force, 0.0, 60.0))
        if self.cracked:                                                     # the button is gone: nothing clicks now
            return dict(lifted=0.0, broke=1.0, slip=0.0, peak=level / 100.0, pain=0.0, effort=0.0, heft=self._heft,
                        load=self._heft, airborne=0.0)
        stiff, deepest, cracked, imp = self._press(level, ramp_time(speed))
        clicked = deepest >= self.dc and not cracked
        if cracked:
            self.cracked = True
            self.model.geom_rgba[self.gid["capg"], :3] *= 0.35               # the cracked cap, for the camera
            self._rest()
        lifted = 0.0 if cracked else (1.0 if clicked else CLICK_LIFT * min(deepest / self.dc, 1.0))
        heft = HEFT_PER_NMM * stiff / 1000.0
        self._heft = heft
        return dict(lifted=float(lifted), broke=float(cracked), slip=0.0 if cracked else float(1.0 - lifted),
                    peak=level / 100.0, pain=0.0, effort=imp / LEVEL_N / 100.0, heft=float(heft), load=float(heft),
                    airborne=float(clicked))

    def probe(self, force: float = PROBE_LEVEL, speed: float = 0.1, lift: float = 0.03):
        """The gentle test version: a slow test press at the gentlest level, then released (the object is not finished).
        airborne = 1 if it already clicked; heft = the felt stiffness."""
        return self.attempt(force, speed, lift)

    # ------------------------------------------------------------------ the oracle's knowledge
    def need_level(self) -> float:
        """The static force at the click (the peak of the force-depth curve), in levels."""
        return self.need_n / LEVEL_N

    def clicks_at(self, level: float) -> bool:
        """Would a press at `level` click the current button (ignoring fragility)? Simulated; leaves the button at rest."""
        deepest = self._press(float(level), ramp_time(0.3), breakable=False)[1]
        self._rest()
        return deepest >= self.dc

    def oracle_force(self) -> float:
        """The gentlest level in FORCES that clicks the button without cracking it (margin x1.2), simulated. Levels well
        below the static click force are skipped (an overdamped cap cannot click there)."""
        if self._oracle is None:
            safe = [float(L) for L in FORCES if L * MARGIN < self.obj.break_force]
            ok = next((L for L in safe if L >= 0.99 * self.need_level() and self.clicks_at(L)), None)
            self._oracle = ok if ok is not None else (safe[-1] if safe else float(FORCES[0]))
        return self._oracle

    def breaks_at(self, F: float) -> bool:
        return F * MARGIN >= self.obj.break_force


TASK = Task("press", FAMILIES, LOOKALIKE, NOVEL, PressEnv, change,
            "press a spring button until it clicks without breaking it: hidden stiffness and fragility; crack = irreversible",
            change_all=cold_room)
