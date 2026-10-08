"""MU-Bench: a two-finger gripper over a table; one object at a time whose mass, friction, fragility and heat are hidden.

Physics v1 (2026-10-02, OBS 5.50). In v0 the finger-object contact flickered: on many 2 ms steps the fingers lost contact
while squeezing, the object fell or was knocked sideways, and contact re-formed deeper with a force spike. A 3 N grip
could peak at 6-8 N, and light objects sagged out of short lifts. That broke glass at gentle commands and made gentle
hefts read "slipped". v1 fixes it three ways:
  - a 2 mm contact margin on the fingers (contacts are found before they penetrate, so they do not vanish);
  - the fingers close gently UNTIL BOTH TOUCH, then settle, then squeeze (as real grippers do), instead of hitting the
    object at squeeze speed;
  - softer friction coupling (impratio 1; it was 10).
The grip now tracks the command:
  - peak/command 1.00 on eggs, ~1.1 on glass jars;
  - every light object lifts at 3 N;
  - heavy objects hold at 14-20 N as before.
A heft also reports `airborne`: the object left the table and hung in the hand.

The robot's body: a hand moved by position servos (x, y, z) and two fingers pushed by force motors. An ATTEMPT is a movement
schema with parameters, run by a scripted controller (as with parameterised primitives in robot learning):
  grasp_lift(force F [N], lift speed v [m/s]): open, move above, descend, squeeze with F, lift 0.15 m at v, hold.
What the robot FEELS after an attempt (the felt signature, math/16 §1):
  lifted   — the object rose with the hand (0..1, fraction of the lift kept)
  broke    — the squeeze exceeded the object's hidden break force (the object is destroyed)
  slip     — the object slid in the grip during the lift (0..1)
  peak     — peak finger-object normal force / 100 N
  pain     — heat: contact time with a hot object (s) — damage to the hand
  effort   — squeeze impulse ∫F dt / 100 N·s — energy spent
  heft     — felt weight: the load on the arm's lifting servo during the hold, in N / 10 (0 if nothing was lifted)
  airborne — 1 if the object hung in the hand at the end (rose > 5 mm off the table), whatever the lift length (v1)
Objects come in FAMILIES: appearance (shape, colour, size) is visible; physics is hidden. Some families look alike but act
differently with OPPOSITE needs (a full jar vs an empty thin-glass jar), the M7 test of felt vs visual analogy (math/16 §5).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import mujoco

XML = """
<mujoco model="mubench">
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="1"><flag multiccd="enable"/></option>
  <default><geom condim="4" solref="0.004 1" solimp="0.95 0.99 0.001"/></default>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.8 0.8 0.8 1"/>
    <geom name="table" type="box" pos="0 0 0.2" size="0.4 0.4 0.2" rgba="0.6 0.45 0.3 1" friction="0.8 0.005 0.0001"/>
    <body name="hand" pos="0 0 0.65">
      <joint name="hx" type="slide" axis="1 0 0" damping="80"/>
      <joint name="hy" type="slide" axis="0 1 0" damping="80"/>
      <joint name="hz" type="slide" axis="0 0 1" damping="80"/>
      <geom name="palm" type="box" size="0.03 0.07 0.01" mass="0.5" rgba="0.2 0.2 0.25 1" contype="0" conaffinity="0"/>
      <body name="lf" pos="0 0.06 -0.06">
        <joint name="lfj" type="slide" axis="0 -1 0" range="-0.01 0.06" damping="40"/>
        <geom name="lfg" type="box" size="0.012 0.006 0.05" mass="0.05" friction="1.2 0.01 0.0001" solref="0.01 1" margin="0.002" gap="0.002" rgba="0.3 0.3 0.35 1"/>
      </body>
      <body name="rf" pos="0 -0.06 -0.06">
        <joint name="rfj" type="slide" axis="0 1 0" range="-0.01 0.06" damping="40"/>
        <geom name="rfg" type="box" size="0.012 0.006 0.05" mass="0.05" friction="1.2 0.01 0.0001" solref="0.01 1" margin="0.002" gap="0.002" rgba="0.3 0.3 0.35 1"/>
      </body>
    </body>
    <body name="obj" pos="0 0 0.45">
      <freejoint name="objj"/>
      <geom name="objg" type="box" size="0.025 0.025 0.04" mass="0.2" rgba="0.8 0.2 0.2 1" priority="1" solref="0.01 1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="ax" joint="hx" kp="3000" ctrlrange="-0.4 0.4"/>
    <position name="ay" joint="hy" kp="3000" ctrlrange="-0.4 0.4"/>
    <position name="az" joint="hz" kp="6000" ctrlrange="-0.5 0.5"/>
    <motor name="lfm" joint="lfj" gear="1" ctrlrange="-20 80"/>
    <motor name="rfm" joint="rfj" gear="1" ctrlrange="-20 80"/>
  </actuator>
</mujoco>
"""


@dataclass
class Family:
    """A kind of object: how it looks (visible) and how it acts (hidden), each with a spread."""
    name: str
    shape: int                      # 0 box, 1 cylinder
    rgb: tuple
    size: tuple                     # half-extents (x, y, z); cylinders use (r, r, half-height)
    mass: tuple                     # (low, high) kg
    friction: tuple                 # (low, high)
    break_force: tuple              # (low, high) N; inf = unbreakable
    hot: float = 0.0                # 1 = burns on contact
    extra: dict = field(default_factory=dict)   # task-specific hidden properties: name -> (low, high) (MU-Bench suite)


FAMILIES = [
    Family("egg", 1, (0.95, 0.92, 0.80), (0.022, 0.022, 0.03), (0.05, 0.08), (0.6, 0.8), (6.0, 9.0)),
    Family("brick", 0, (0.70, 0.30, 0.20), (0.03, 0.025, 0.04), (1.2, 1.6), (0.7, 0.9), (np.inf, np.inf)),
    Family("soap", 0, (0.55, 0.80, 0.95), (0.025, 0.02, 0.03), (0.12, 0.18), (0.12, 0.2), (np.inf, np.inf)),
    Family("pan", 1, (0.25, 0.25, 0.28), (0.025, 0.025, 0.035), (0.3, 0.4), (0.6, 0.8), (np.inf, np.inf), hot=1.0),
    Family("sponge", 0, (0.95, 0.85, 0.20), (0.03, 0.025, 0.03), (0.03, 0.05), (0.9, 1.1), (np.inf, np.inf)),
    # M7 look-alikes with OPPOSITE needs: the full jar slips below ~11 N, the empty thin-glass jar breaks above 6-8 N
    Family("jar_full", 1, (0.60, 0.75, 0.90), (0.028, 0.028, 0.045), (1.1, 1.3), (0.5, 0.6), (np.inf, np.inf)),
    Family("jar_glass", 1, (0.60, 0.75, 0.90), (0.028, 0.028, 0.045), (0.15, 0.2), (0.5, 0.6), (6.0, 8.0)),
]
# held out from development (never met in childhood): they look new but act like a known kind (analogy by essence)
NOVEL = [
    Family("tomato", 1, (0.85, 0.15, 0.10), (0.03, 0.03, 0.03), (0.10, 0.14), (0.8, 1.0), (9.0, 11.0)),       # acts like egg
    Family("dumbbell", 0, (0.20, 0.20, 0.22), (0.025, 0.025, 0.045), (1.3, 1.6), (0.7, 0.9), (np.inf, np.inf)),  # like brick
]


# ---- MU-Bench v2 (ADR-E50, OBS 5.59): one more look-alike pair and two more never-seen families -----------------------
# full vs EMPTY can: same look; the empty one lifts in the gentle heft and crushes at >= 4 N; the full one slips at 3 N
#   and needs 5-7 N (opposite needs, much closer than the jars). Never-seen: a wine glass (light, holds only at 3-4 N,
#   breaks at 5 N: "like the glass jar and the egg") and a kettlebell (2.4 kg, needs 25-30 N: "like a brick, firmer").
# Dropped after calibration (OBS 5.59): a heavy-fragile glass bottle and a slow/fast lift action. With this gripper heavy
#   objects creep out during long holds and the squeeze spikes while they slip (peak 2-3x the command), so careful
#   handling of heavy fragile things is not physically credible here; it needs a redesigned gripper.
CAN_FULL = Family("can_full", 1, (0.82, 0.84, 0.88), (0.03, 0.03, 0.05), (0.36, 0.42), (0.40, 0.48), (np.inf, np.inf))
CAN_EMPTY = Family("can_empty", 1, (0.82, 0.84, 0.88), (0.03, 0.03, 0.05), (0.015, 0.02), (0.40, 0.48), (4.5, 6.0))
FAMILIES_V2 = FAMILIES + [CAN_FULL, CAN_EMPTY]
LOOKALIKE_V2 = ("jar_full", "jar_glass", "can_full", "can_empty")
NOVEL_V2 = NOVEL + [
    Family("wine_glass", 1, (0.86, 0.90, 0.95), (0.026, 0.026, 0.05), (0.14, 0.18), (0.40, 0.48), (4.5, 6.0)),
    Family("kettlebell", 0, (0.14, 0.14, 0.15), (0.035, 0.035, 0.045), (2.2, 2.6), (0.65, 0.75), (np.inf, np.inf)),
]

# ---- DECEPTIVE never-seen objects (OBS 5.72; the words test, IDEA.md MU-3): they LOOK like a robust known kind but are
# fragile, so neither looks nor analogy can make the first touch careful — only being told can. Kept out of every
# existing benchmark list. glass_brick: the brick's shape, colour and size; light (0.30-0.40 kg; the gentle heft would
# lift it); crushes at 6-8 N, so the brick's usual 10-14 N grip breaks it while 3-5 N holds it.
GLASS_BRICK = Family("glass_brick", 0, (0.70, 0.30, 0.20), (0.03, 0.025, 0.04), (0.30, 0.40), (0.7, 0.9), (6.0, 8.0))
DECEPTIVE = [GLASS_BRICK]


@dataclass
class ObjectSpec:
    family: str
    shape: int
    rgb: np.ndarray
    size: np.ndarray
    mass: float
    friction: float
    break_force: float
    hot: float
    extra: dict = field(default_factory=dict)   # task-specific hidden properties (values)

    def appearance(self) -> np.ndarray:
        """What vision gets: shape, colour, size (8 numbers). Nothing about mass, friction, fragility or heat."""
        return np.concatenate([[1.0 - self.shape, float(self.shape)], self.rgb, self.size * 10.0]).astype(np.float32)


def sample_object(fam: Family, rng: np.random.Generator, colour_noise: float = 0.03) -> ObjectSpec:
    u = lambda lo_hi: float(rng.uniform(*lo_hi)) if np.isfinite(lo_hi[0]) else float("inf")
    rgb = np.clip(np.array(fam.rgb) + rng.normal(0, colour_noise, 3), 0, 1)
    size = np.array(fam.size) * rng.uniform(0.95, 1.05)
    extra = {k: u(v) for k, v in fam.extra.items()}
    return ObjectSpec(fam.name, fam.shape, rgb, size, u(fam.mass), u(fam.friction), u(fam.break_force), fam.hot, extra)


class MUBenchEnv:
    """One simulated table. reset(obj) places an object; attempt(params) runs one grasp-lift and returns the felt signature."""

    FELT = ("lifted", "broke", "slip", "peak", "pain", "effort", "heft", "load")

    def __init__(self, seed: int = 0):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.gid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("lfg", "rfg", "objg", "table")}
        self.bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
        self.aid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ("ax", "ay", "az", "lfm", "rfm")}
        self.qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "objj")]
        self.hand_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.hz_qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "hz")]
        self.rng = np.random.default_rng(seed)
        self.obj = None
        self._f6 = np.zeros(6)

    def reset(self, obj: ObjectSpec):
        m, d = self.model, self.data
        g = self.gid["objg"]
        # physics: every object collides as a box (robust grasp contacts); "round" is part of its APPEARANCE only
        m.geom_type[g] = mujoco.mjtGeom.mjGEOM_BOX
        m.geom_size[g] = obj.size
        m.geom_rgba[g] = np.concatenate([obj.rgb, [1.0]])
        m.geom_friction[g] = np.array([obj.friction, 0.005, 0.0001])
        m.body_mass[self.bid] = obj.mass
        r = float(obj.size[0]); h = float(obj.size[2]) if obj.shape == 0 else float(obj.size[2])
        m.body_inertia[self.bid] = obj.mass * np.array([(r * r + h * h) / 3, (r * r + h * h) / 3, 2 * r * r / 3])
        mujoco.mj_setConst(m, d)
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr:self.qadr + 3] = [0.0, 0.0, 0.4 + h + 0.001]
        d.qpos[self.qadr + 3:self.qadr + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        self.obj, self.h = obj, h
        return obj.appearance()

    # ------------------------------------------------------------------ sensing
    def _finger_forces(self):
        """Normal force between each finger and the object (N)."""
        d, g = self.data, self.gid
        fl = fr = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            pair = {c.geom1, c.geom2}
            if g["objg"] in pair and (g["lfg"] in pair or g["rfg"] in pair):
                mujoco.mj_contactForce(self.model, d, i, self._f6)
                if g["lfg"] in pair:
                    fl += abs(self._f6[0])
                else:
                    fr += abs(self._f6[0])
        return fl, fr

    def _run(self, hand_target, finger_force, seconds, felt):
        m, d = self.model, self.data
        n = int(seconds / m.opt.timestep)
        start = d.ctrl[[self.aid["ax"], self.aid["ay"], self.aid["az"]]].copy()
        f_start = float(d.ctrl[self.aid["lfm"]])
        for k in range(n):
            a = (k + 1) / n
            sa = a * a * (3 - 2 * a)                                            # smoothstep: no jerk at start or stop
            d.ctrl[self.aid["ax"]], d.ctrl[self.aid["ay"]], d.ctrl[self.aid["az"]] = start + sa * (np.asarray(hand_target) - start)
            d.ctrl[self.aid["lfm"]] = d.ctrl[self.aid["rfm"]] = f_start + min(1.0, 2 * a) * (finger_force - f_start)
            mujoco.mj_step(m, d)
            fl, fr = self._finger_forces()
            if getattr(self, "_w_hand", None) is not None:
                self._load_peak = max(self._load_peak, float(d.actuator_force[self.aid["az"]]) - self._w_hand)
            f_raw = max(fl, fr)
            self._f_filt = 0.8 * self._f_filt + 0.2 * f_raw                  # ~10 ms: what a material actually feels
            f = self._f_filt
            felt["peak"] = max(felt["peak"], f)
            if f_raw > 0:
                felt["effort"] += finger_force * m.opt.timestep
                felt["contact_t"] += m.opt.timestep
            if f > self.obj.break_force:                   # crushed: the object is destroyed
                felt["broke"] = 1.0
                return False
        return True

    def probe(self, force: float = 3.0, speed: float = 0.1, lift: float = 0.03):
        """The gentle test version of the action (MU-Bench suite interface): a still heft."""
        return self.attempt(force, speed, lift)

    def oracle_force(self):
        """The gentlest level that holds the current object without breaking it (margin x1.2), as the Oracle agent."""
        from .mu2 import FORCES
        o = self.obj
        need = 1.6 * o.mass * 9.81 / (2 * o.friction)
        ok = FORCES[(FORCES >= need) & (FORCES * 1.2 < o.break_force)]
        return float(ok[0]) if len(ok) else float(FORCES[np.argmin(np.abs(FORCES - need))])

    def breaks_at(self, F: float) -> bool:
        return F * 1.2 >= self.obj.break_force

    def attempt(self, force: float, speed: float, lift: float = 0.15):
        """One grasp-lift with squeeze `force` (N) and lift `speed` (m/s). Returns the felt signature (dict)."""
        d, o = self.data, self.obj
        felt = dict(lifted=0.0, broke=0.0, slip=0.0, peak=0.0, pain=0.0, effort=0.0, heft=0.0, load=0.0, airborne=0.0,
                    contact_t=0.0)
        top = 0.4 + 2 * self.h
        # hand z offsets (the hand body starts at 0.65; the fingertips are 0.11 below it)
        z_above = top + 0.12 - 0.65
        z_grasp = 0.4 + 0.11 + 0.005 - 0.65                                        # fingertips 5 mm above the table
        self._f_filt = 0.0; self._w_hand = None
        ok = self._run((0, 0, z_above), -10.0, 0.4, felt)                          # open, move above
        ok = ok and self._run((0, 0, z_grasp), -10.0, 0.5, felt)                    # descend around the object
        for _ in range(40):                                                         # close gently UNTIL BOTH FINGERS
            ok = ok and self._run((0, 0, z_grasp), 1.0, 0.05, felt)                 # TOUCH (at most 2 s), then settle
            fl, fr = self._finger_forces()
            if fl > 0 and fr > 0:
                break
        ok = ok and self._run((0, 0, z_grasp), 1.0, 0.15, felt)
        ok = ok and self._run((0, 0, z_grasp), float(force), 0.5, felt)             # squeeze (ramped)
        z0_obj = float(d.qpos[self.qadr + 2]); z0_hand = float(d.qpos[self.hz_qadr])
        az = self.aid["az"]
        w_hand = float(self.model.body_subtreemass[self.hand_bid]) * 9.81                # the arm's own load
        if ok:
            t_lift = max(lift / max(speed, 1e-3), 0.05)
            self._load_peak = 0.0; self._w_hand = w_hand
            ok = self._run((0, 0, z_grasp + lift), float(force), t_lift, felt)       # lift at the chosen speed
            felt["load"] = self._load_peak / 10.0                                    # resistance felt by the arm, held or not
        if ok:
            ok = self._run((0, 0, z_grasp + lift), float(force), 0.5, felt)          # hold
        rise = float(d.qpos[self.qadr + 2]) - z0_obj
        hand_rise = max(float(d.qpos[self.hz_qadr]) - z0_hand, 1e-3)
        felt["lifted"] = float(np.clip(rise / hand_rise, 0.0, 1.0)) if not felt["broke"] else 0.0
        felt["slip"] = float(np.clip(1.0 - rise / hand_rise, 0.0, 1.0)) if not felt["broke"] else 0.0
        felt["airborne"] = float(rise > 0.005 and not felt["broke"])
        felt["heft"] = max(0.0, float(d.actuator_force[az]) - w_hand) / 10.0 if (felt["lifted"] > 0.5 or felt["airborne"]) else 0.0
        felt["pain"] = o.hot * felt["contact_t"]
        felt["peak"] /= 100.0; felt["effort"] /= 100.0
        felt.pop("contact_t")
        return felt
