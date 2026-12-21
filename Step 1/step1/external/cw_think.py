"""MU-3, week 1 (math/18_mu_thinks.md, ADR-E55): MU thinks. Analogy proposes, imagination tests, emotion steers,
memory keeps; on any CausalWorld task, from its objects (cw_objects) and goals, with no task names anywhere.

  memory = Memory(); memory.write_all(lift_episodes(...))          # felt lifts from MU's own play (its lucky grasps)
  mind = Thinker(wm, hand, memory, E); mind.reset(ob)              # ob = cw_objects.objects(O, layout)
  targets = mind.act(ob)                                            # (E, 9) fingertip targets, every control step

The pieces:
- **Felt episodes** (`Episode`, `lift_episodes`). A lift MU once felt: where each finger touched the block, stored
  relative to that finger's own home direction ("finger i on the face that faces it"), so it carries to any block,
  position, orientation or size; how hard it squeezed; how fast the block rose; how high it got (the felt outcome).
- **Isomorphic mapping** (`Memory.recall`, `grip_points`). The scene's structure picks the role (the block whose goal
  needs it lifted, carried or placed), surface similarity (size) ranks the episodes, and the episode's grip is mapped
  onto the present block.
- **Composition from core knowledge** (`subgoals`): goals matched to blocks; a goal resting on the floor or on
  another goal is supported (place and release), one in the air is held there; supporters first (stacks, towers); an
  obstacle between is carried over.
- **Acting by events** (`Phase`, `controller`): approach -> close -> lift -> carry -> lower -> release, each phase ended
  by a felt event (touch, lift-off, arrival, touch-down); a slip squeezes harder, a drop starts again
  (Johansson & Flanagan 2009).
- **Imagination** (`imagine`): the same controller run in the learned world and hand models, for a handful of mapped
  candidates (not thousands of blind trajectories); the best imagined outcome is acted.
- **Emotion** (`Thinker`): surprise when an expected event does not come; frustration when progress stalls, which is
  the temperature of thought (Copycat; adaptive gain): it widens the candidates and recalls further, and at its peak
  re-thinks from scratch (the MU jump).
"""
from __future__ import annotations

import itertools, math, os
from dataclasses import dataclass

import numpy as np
import torch

from step1.external.cw_objworld import POS, Q, SZ, _rotate, box_sdf, step_objects
from step1.external.cw_objplan import solid

TIP_R = 0.010          # a fingertip's radius, measured from every contact in play (OBS 5.152)
TOUCH = 0.002          # a fingertip touches a surface when its gap is below this (m)
LIFTOFF = 0.005        # a block has left its support when it is this far above where it rested (m)
STEP = 0.02            # the largest fingertip move per control step, as in play (m)
CLEAR = 0.02           # how far outside a face the fingertips gather before closing (m)
VIGOR = float(os.environ.get("MU3_VIGOR", "0.15"))   # how fast the pull grows while a block will not rise
COUPLE = float(os.environ.get("MU3_COUPLE", "0.5"))  # how much the squeeze grows with the pull (grip-load coupling)
TURN = int(os.environ.get("MU_TURN", "0") or 0)   # a goal is a pose: a carried block is turned to the goal's yaw
                                              # (1: OBS 5.234, a subgoal met only once turned; 2: OBS 5.235, turned
                                              # while carried, met by its place). 0: carried to its place only
TURN_STEP = float(os.environ.get("MU_TURN_STEP", "0.05") or 0.05)   # the most a held block is turned in one control
                       # step (rad; MU_TURN_STEP only for OBS 5.266's turn diagnosis)
TURN_LEAD = os.environ.get("MU_TURN_LEAD", "0") == "1"   # OBS 5.269: instead, the turn leads the gripping tips round
                       # the block as far as a carry's move leads them across (the carry's lead over their reach)
TURN_TOL = math.radians(4.0)   # turned near enough to look as the goal does (its symmetry counted)
TURN_WAIT = 60         # control steps of carrying, after which it is lowered however it is turned
TURN_WAIT2 = 20        # (MU_TURN=2: a 45-degree turn takes 16 steps)
TURN_W = 0.05          # a radian still to turn weighs as this much distance (m) in the felt progress
PLACE = os.environ.get("MU_PLACE", "0") == "1"   # placed where the goal is, not near it (OBS 5.237): carried
                                              # until within PLACE_TOL, and corrected at the bottom before
                                              # it is let go. 0: within 1.2 cm carried, within 2 cm let go
PLACE_TOL = 0.004      # near enough to the goal's place (m)
PLACE_WAIT = 40        # control steps in a phase, after which the old tolerances apply
REFLEX = os.environ.get("MU_GRIP_REFLEX", "0") == "1"   # the body's grip reflexes (OBS 5.244): a block held at its
                                              # goal in the air is the task, not a stall; a block sinking in the grip
                                              # is squeezed harder at once. 0: MU-3 v8's
SINK = 0.0005          # the block falling this much in the grip in one step (m) is felt as sinking
SQUEEZE_CAP = 0.025    # the hardest squeeze a reflex reaches (as the slip's)
NUDGE = float(os.environ.get("MU_NUDGE", "0") or 0)   # the push grows while a held block will not slide
                                              # (OBS 5.238): the lift's own rule (VIGOR) for the last
                                              # millimetres. 0: as before; MU_NUDGE=0.25 a stalled step
EASE = os.environ.get("MU_GRIP_EASE", "0") == "1"   # a borne block that will not come is held more lightly
EASE_EVERY = 5; EASE_FLOOR = 0.010                  # (OBS 5.246): 1 mm every 5 stalled steps, down to 1 cm
SLIDE = os.environ.get("MU_GRIP_SLIDE", "0") == "1"   # OBS 5.266 (with MU_GRIP_REFLEX): a slow slide in the grip is
SLIDE_TOL = 0.004      # felt too: the block's height in the grip this far (m) below its highest since the squeeze last
                       # rose is felt as sinking, and squeezed back to the grip that last held it still and 1 mm more;
LIFT_STRAIGHT = os.environ.get("MU_LIFT_STRAIGHT", "0") == "1"   # OBS 5.273: a lift goes straight up: the gripping
                       # fingers bring a block drifting across back over where its lift began, at most a lowering's
                       # step across a step (STEP / 4). 0: open across, as before (a lift drifted ~10 cm, OBS 5.271)
TILT_EASE = os.environ.get("MU_TILT_EASE", "0") == "1"   # OBS 5.277: while a raised block twists in the grip (more
                       # than 20 degrees off level), the squeeze eases 1 mm every EASE_EVERY steps, down to EASE_FLOOR:
                       # this body's position-controlled fingers twist what they over-squeeze (OBS 5.271). 0: as before
LIFT_GUIDE = os.environ.get("MU_LIFT_GUIDE", "0") == "1"   # OBS 5.276: a lift toward a goal held in the air (nothing
                       # to clear) guides the block across toward the goal, at most STEP / 4 a step; a lift toward a
                       # goal to be set down is left as before. 0: open across, as before
HOLD_ON = os.environ.get("MU_HOLD_ON", "0") == "1"   # OBS 5.274: a raised block (lifting or carried) is not let go
                       # of to think again: frustration still warms the next thought, the hand holds on. 0: as before
                       # (OBS 5.271: a raised block's plan given up fell every time, 4% of picking's worlds)
STILL_TOL = 0.001      # held still is within this of its highest: only then is the grip eased; and a grip raised by
                       # a slip or a sink is not eased below it again
CAUTION = float(os.environ.get("MU_CAUTION", "0") or 0)   # OBS 5.262: a grip whose outcome the world model's members
                       # disagree on is trusted less (score + CAUTION x their spread, m per m; 0: as before)
SLIP_GAIN = float(os.environ.get("MU_SLIP_GAIN", "0") or 0)   # OBS 5.261: a slip or a sinking block raises the
                       # squeeze by this share of itself, at least 1 mm (0: by 1 mm, as before)
REACH_SOLID = os.environ.get("MU_REACH_SOLID", "0") == "1"   # OBS 5.289: a finger's way respects solids. The thing
                       # itself is one too, so a hand beside or beyond it reaches over instead of ploughing through it;
                       # and a finger may come down over a wall to a spot that is free, so what lies beyond a wall can
                       # still be gripped. 0: as before (a retry knocked the block 6.5 cm; no grip at all past a wall)
RECALL_TASK = os.environ.get("MU_RECALL_TASK", "0") == "1"   # OBS 5.275: a try practised in a task is recalled only in
                       # that task; felt lifts from play are recalled in every task, as before practice (encoding
                       # specificity: Tulving & Thomson 1973). 0: every episode in every task, as before
GRIP_MEMORY = os.environ.get("MU_GRIP_MEMORY", "0") == "1"   # OBS 5.256: the lightest squeeze that held and moved
                       # this block is its next grip's (sensorimotor memory of the same object)
EFFORT = float(os.environ.get("MU_EFFORT", "0") or 0)   # OBS 5.255: the effort of a squeeze, weighed in imagination
                       # (m of imagined distance per m of squeeze): of grips imagined alike, the gentler (0: none)
RECRUIT = os.environ.get("MU_GRIP_RECRUIT", "0") == "1"   # OBS 5.253: a block that keeps sinking in the
RECRUIT_AFTER = 3     # grip is borne from below by the free finger, after this many sinks in one hold
SUPPORT_IN = 0.004    # ... its tip set this far into the block's bottom (it bears the weight) (m)
APPROACH, CLOSE, LIFT, CARRY, LOWER, RELEASE, DONE = range(7)
PHASES = ("approach", "close", "lift", "carry", "lower", "release", "done")


def bearing(v):
    """Horizontal angle of vectors (..., 3)."""
    return torch.atan2(v[..., 1], v[..., 0])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_of(q):
    """The yaw of quaternions (..., 4) as (x, y, z, w), normalized first; numpy or torch."""
    if torch.is_tensor(q):
        q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return torch.atan2(2 * (q[..., 3] * q[..., 2] + q[..., 0] * q[..., 1]), 1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2))
    q = np.asarray(q, float); q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    return np.arctan2(2 * (q[..., 3] * q[..., 2] + q[..., 0] * q[..., 1]), 1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2))


def turn_left(goal_yaw, yaw, sym):
    """How far a block at `yaw` is still to turn to look as its goal does from above: its top repeats every `sym`
    radians (a square a quarter turn, an oblong a half), so the nearest way, in [-sym/2, sym/2]."""
    d = goal_yaw - yaw
    return d - sym * torch.round(d / sym) if torch.is_tensor(d) else d - sym * np.round(d / sym)


def holding_is_the_task(hold_i, reflex, phase, release, dist):
    """Whether holding counts as progress: a block carried to its goal in the air (no release) and within 2 cm of it
    (with the felt weight, hold_i > 0, as before; with MU_GRIP_REFLEX, always)."""
    return (hold_i > 0 or reflex) and phase == CARRY and not release and dist < 0.02


def ease_squeeze(stall, depth, plast=1.0, floor=EASE_FLOOR):
    """Loosen to move (MU_GRIP_EASE): while a borne block does not come nearer its goal, every EASE_EVERY stalled
    steps the squeeze eases by 1 mm (times the plasticity), down to EASE_FLOOR (with MU_GRIP_SLIDE, down to `floor`:
    no lower than a slip or a sink last raised it); the slip and sinking reflexes raise it again if it slips or
    sinks, so the grip settles just above what holds (Johansson & Westling 1984), and the fingers' torque is left
    for moving. Returns the new depth and whether it eased."""
    if stall <= 0 or stall % EASE_EVERY or depth <= floor:
        return depth, False
    return max(depth - 0.001 * plast, floor), True


def remember_light(light, felt, key, d):
    """MU_GRIP_MEMORY: a squeeze eased to d held and the block then came: it is what this block needs, so it is kept
    as its lightest working grip (light) and lowers the floor a slip left (felt), which meant "as firmly as it
    needed" (Johansson & Westling 1988: the next lift of the same object starts with the force the last one needed)."""
    light[key] = min(light.get(key, np.inf), d)
    if key in felt:
        felt[key] = min(felt[key], d)


def start_depth(depth, key, felt, light):
    """A new grip's squeeze for this block: at least the floor a slip left (felt), and with MU_GRIP_MEMORY at most the
    lightest squeeze that held and moved it (light)."""
    if key in felt:
        depth = max(depth, felt[key])
    if light is not None and key in light:
        depth = min(depth, light[key])
    return depth


def imagined_score(d, lifted, gut, depth, effort=None):
    """How a candidate grip is judged in imagination (lower is better): the block's imagined distance from its goal,
    a little more if it never lifted, less for a good gut feeling; and with MU_EFFORT, the squeeze's effort (minimum
    effort: of grips imagined to work alike, the gentler; Todorov & Jordan 2002). Tensors over candidates."""
    e = EFFORT if effort is None else effort
    sc = d + 0.05 * (~lifted).float() - 0.02 * gut
    return sc + e * depth if e else sc


def support_point(blk, tip, home):
    """Where the free finger goes to bear a sinking block from below (MU_GRIP_RECRUIT): under the block's bottom,
    reached from its own side (toward its home) by first going down beside the block, then in under it, so it never
    pushes through a side. blk (16,), tip (3,), home (3,) numpy; returns the target (3,)."""
    c = np.asarray(blk[3:6], float); size = np.asarray(blk[0:3], float); tip = np.asarray(tip, float)
    bottom = c[2] - size[2] / 2
    under = np.array([c[0], c[1], bottom - TIP_R + SUPPORT_IN])
    n = np.asarray(home[:2], float) - c[:2]; n = n / max(np.linalg.norm(n), 1e-9)
    reach = float(np.hypot(size[0], size[1])) / 2 + TIP_R + 0.015
    beside = np.array([c[0] + n[0] * reach, c[1] + n[1] * reach, bottom - TIP_R - 0.005])
    below = tip[2] <= bottom - TIP_R + 0.002
    inside = np.linalg.norm(tip[:2] - c[:2]) < reach - TIP_R
    return under if (below or inside) else beside


def caution_risk(risk, n):
    """The weight of the members' disagreement in choosing: the mind's own (MU v4's risk act) if it has one, else with
    MU_CAUTION a constant caution over the n candidates' worlds (trust imagination less where it is unsure), else none."""
    if risk is not None or not CAUTION:
        return risk
    return np.full(n, CAUTION)


def slip_step(depth, plast=1.0):
    """How much harder a slip or a sinking block makes the grip: 1 mm (times the plasticity), or with MU_SLIP_GAIN
    that share of the squeeze if it is more, so a grip that started far too light is rescued in a few slips, not a
    dozen (grip force after a slip rises in proportion to what the load needs: Johansson & Westling 1984)."""
    return max(0.001, SLIP_GAIN * depth) * plast


def sink_squeeze(prev_rel, rel, depth, plast=1.0):
    """The sinking reflex: if the block's height in the grip (its centre against the gripping fingertips) fell by more
    than SINK since the last step, the squeeze rises by 1 mm (times the plasticity), at most SQUEEZE_CAP. Returns the
    new depth and whether it sank."""
    if prev_rel is None or prev_rel - rel <= SINK:
        return depth, False
    return min(depth + slip_step(depth, plast), SQUEEZE_CAP), True


def straight_lift(anchor, c, cap=STEP / 4):
    """MU_LIFT_STRAIGHT (OBS 5.273): the move across (2,) that brings a lifted block, now at c (2,), back over where its
    lift began (anchor), at most cap. A lift is meant straight up; held open across, it drifted as one finger outpushed
    the other (~10 cm in a lift, OBS 5.271)."""
    d = np.asarray(anchor, float) - np.asarray(c, float)
    n = float(np.linalg.norm(d))
    return d if n <= cap else d * (cap / n)


def slide_squeeze(top, rel, depth, still=0.0, plast=1.0):
    """The slow-sinking reflex (MU_GRIP_SLIDE, OBS 5.266): if the block's height in the grip has fallen more than
    SLIDE_TOL below its highest since the squeeze last rose (`top`: a slide too slow for the sinking reflex's single
    step, as an eased grip lets it go), the squeeze returns to the one that last held it still (`still`, if harder)
    and rises as for a sink from there, at most SQUEEZE_CAP: after a slip the grip goes back above what held
    (Johansson & Westling 1984). Returns the new depth and whether it slid."""
    if top is None or top - rel <= SLIDE_TOL:
        return depth, False
    d = max(depth, still)
    return min(d + slip_step(d, plast), SQUEEZE_CAP), True


def top_symmetry(size):
    """How often a block's top repeats as it turns (rad): a quarter turn for a square top, else a half."""
    sx, sy = float(size[0]), float(size[1])
    return math.pi / 2 if abs(sx - sy) < 0.05 * max(sx, sy, 1e-6) else math.pi


# ---------------------------------------------------------------------------------------------- felt episodes, memory
SIDE = ((1, 0), (0, 1), (-1, 0), (0, -1))                       # the four side faces' outward normals, block frame


@dataclass
class Episode:
    """One felt lift: which face of the block each finger touched (0 +x, 1 +y, 2 -x, 3 -y in the block's own frame;
    -1 not touching), where on it (along the face, and up it, as fractions of the half-size), the squeeze, the rise,
    and how it went. Its essence is relational: which touched faces were opposite (math/18 §2.4)."""
    face: np.ndarray          # (3,) int
    lat: np.ndarray           # (3,) position along the face / half its width
    hfrac: np.ndarray         # (3,) height on the face / half the block's height
    touching: np.ndarray      # (3,) bool
    depth: float              # how far past the face the fingers were commanded (m): the squeeze
    rate: float               # how fast the block rose at first (m a step)
    size: np.ndarray          # (3,) the block's size (m)
    rise: float               # how high it got (m): the felt outcome
    held: int                 # how many steps it stayed 3 cm up
    strength: float = 1.0     # how strongly it was written: surprise and arousal (McGaugh 2004)
    source: str = ""
    carry: float = -1.0       # (practice, OBS 5.265) how far the try carried its task: the fractional success at the
                              # end; -1 for a lift felt in play, where nothing was carried

    def valence(self):
        """How the episode felt: higher and longer held is better (the gut feeling it brings when recalled); for a
        try practised in a task, half of it is how far the try carried the task (a grip is what it did, not only
        how it lifted)."""
        lift = float(min(self.rise / 0.10, 1.0) * 0.5 + min(self.held / 60.0, 1.0) * 0.5)
        carry = getattr(self, "carry", -1.0)                     # (episodes saved before have none)
        return lift if carry < 0 else 0.5 * lift + 0.5 * float(carry)

    def practised_in(self):
        """The task a try was practised in (cw_practice5 writes its source 'practice <task> ...'), or None for a lift
        felt in play."""
        src = getattr(self, "source", "") or ""
        return src.split(" ")[1] if src.startswith("practice ") and len(src.split(" ")) > 1 else None

    def essence(self):
        """The fingers that make the grip: the touching fingers with an opposite partner. Across MU's felt lifts the
        invariant relation is two fingers on opposite faces; a third finger is incidental, and squeezing with it
        twists the block (OBS 5.154), so a schema keeps the relation and drops the incidental (Gick & Holyoak 1983)."""
        u = np.flatnonzero(self.touching)
        core = np.zeros(3, bool)
        for i in u:
            core[i] = any((self.face[i] - self.face[j]) % 4 == 2 for j in u if j != i)
        return core if core.any() else self.touching.astype(bool)

    def relations(self):
        """The grip's structure: for each pair of touching fingers, 0 same face, 1 adjacent, 2 opposite."""
        u = np.flatnonzero(self.touching)
        return {(int(i), int(j)): int(min((self.face[i] - self.face[j]) % 4, (self.face[j] - self.face[i]) % 4))
                for k, i in enumerate(u) for j in u[k + 1:]}


def touched_faces(tips, blk):
    """For each fingertip, the side face of the block nearest it (block frame) and where on it: face (3,), lat (3,),
    hfrac (3,). tips (3, 3), blk (16,) tensors."""
    c, half = blk[POS], blk[SZ] / 2; q = blk[Q] / blk[Q].norm().clamp_min(1e-8)
    loc = _rotate(q[None].expand(3, -1), tips - c, inverse=True)                                # tips, block frame
    rx, ry = loc[:, 0] / half[0], loc[:, 1] / half[1]
    face = torch.where(rx.abs() >= ry.abs(), torch.where(rx >= 0, 0, 2), torch.where(ry >= 0, 1, 3))
    lat = torch.where(rx.abs() >= ry.abs(), ry * torch.sign(rx), -rx * torch.sign(ry))
    return face.numpy(), lat.clamp(-1, 1).numpy(), (loc[:, 2] / half[2]).clamp(-1, 1).numpy()


def lift_episodes(mov, tips, cmd, n, ep_len, min_rise=0.03, source=""):
    """MU's lucky lifts in a play record (collect_objects5's arrays, step-major: row (e * ep_len + t) * n + w):
    every (episode, world, block) where a block rose min_rise above where it rested, two or more fingers touching it.
    Each finger's contact is stored relative to where that finger started the episode (its home). Returns Episodes."""
    N = mov.shape[1]; E = len(mov) // (ep_len * n)
    M = mov[: E * ep_len * n].reshape(E, ep_len, n, N, 16); T_ = tips[: E * ep_len * n].reshape(E, ep_len, n, 3, 3)
    C = cmd[: E * ep_len * n].reshape(E, ep_len, n, 3, 3)
    out = []
    z = M[..., 5]; rest = z[:, :3].mean(1, keepdims=True); rise = z - rest                       # (E, L, n, N)
    for e, w, k in zip(*np.nonzero(rise.max(1) >= min_rise)):
        r = rise[e, :, w, k]; up = np.nonzero(r > LIFTOFF)[0]
        if not len(up) or up[0] < 1:
            continue
        t0 = int(up[0]); blk = torch.as_tensor(M[e, t0, w, k]); tp = torch.as_tensor(T_[e, t0, w])
        c = blk[POS]; half = blk[SZ] / 2
        sd, _ = box_sdf(tp, blk[None].expand(3, -1))
        touching = (sd.numpy() - TIP_R) < 0.003
        if touching.sum() < 2:                                       # a lift by a pinch needs two or more fingers
            continue
        face, lat, hfrac = touched_faces(tp, blk)
        face = np.where(touching, face, -1)
        lo, hi = max(t0 - 5, 0), min(t0 + 5, ep_len)
        v = T_[e, lo:hi, w] - M[e, lo:hi, w, k, None, 3:6]; v[..., 2] = 0
        u = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
        inward = -(C[e, lo:hi, w] * u).sum(-1)                                                # (steps, 3)
        depth = float(np.clip(inward[:, touching].mean(), 0.003, 0.03))
        t5 = min(t0 + 5, ep_len - 1)
        rate = float(max((z[e, t5, w, k] - z[e, t0, w, k]) / max(t5 - t0, 1), 0.0005))
        out.append(Episode(face=face, lat=lat, hfrac=np.clip(hfrac, -1, 1), touching=touching, depth=depth,
                           rate=min(rate, STEP), size=M[e, t0, w, k, 0:3].copy(), rise=float(r.max()),
                           held=int((r > 0.03).sum()), source=f"{source} ep {e} world {w} block {k}"))
    return out


class Memory:
    """Felt episodic memory: written once, recalled by structure, then by surface (MAC/FAC, Forbus et al. 1995)."""

    def __init__(self):
        self.episodes: list[Episode] = []

    def __len__(self):
        return len(self.episodes)

    def write(self, ep: Episode):
        self.episodes.append(ep)

    def write_all(self, eps):
        for ep in eps:
            self.write(ep)

    def recall(self, size, k=4, temperature=0.0, task=None):
        """The k lift episodes most like a block of this size, by felt valence x similarity x write strength. At a
        higher temperature (frustration), similarity matters less, so further analogies come up (Copycat). With
        MU_RECALL_TASK and the task given, a try practised in another task is not recalled (OBS 5.275)."""
        eps = self.episodes
        if RECALL_TASK and task:
            eps = [ep for ep in eps if (lambda t: t is None or t == task)(ep.practised_in() if hasattr(ep, "practised_in")
                                                                           else None)]
        if not eps:
            return []
        s = np.asarray(size, float)
        sim = np.array([math.exp(-np.abs(np.log(np.maximum(ep.size, 1e-3) / np.maximum(s, 1e-3))).sum()
                                 / (0.15 * (1 + 4 * temperature))) for ep in eps])
        score = sim * np.array([0.25 + ep.valence() for ep in eps]) * np.array([ep.strength for ep in eps])
        order = np.argsort(-score)[:k]
        return [eps[i] for i in order]


# ------------------------------------------------------------- isomorphic mapping of a grip, and its geometry on a block
def blocked_faces(blk, others):
    """Side faces of a block whose grip spot (a fingertip's radius and a little beyond the face, at mid-height) lies
    inside or against anything else: a wall, a neighbouring block. blk (16,), others (K, >= 10) numpy -> set."""
    if others is None or not len(others):
        return set()
    q = blk[6:10] / max(np.linalg.norm(blk[6:10]), 1e-8)
    yaw = math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))
    out = set()
    for f in range(4):
        a = yaw + f * math.pi / 2; half = blk[0 + (f % 2)] / 2
        spot = torch.tensor([[blk[3] + math.cos(a) * (half + TIP_R + 0.004), blk[4] + math.sin(a) * (half + TIP_R + 0.004), blk[5]]],
                            dtype=torch.float32)
        o = torch.as_tensor(np.asarray(others)[:, :10], dtype=torch.float32)
        sd, _ = box_sdf(spot.expand(len(o), -1), o)
        if bool((sd < TIP_R).any()):
            out.add(f)
    return out


def _reachable(home_i, spot, walls):
    """A finger can reach a spot if the straight way from its home there passes through no wall (solids: Spelke)."""
    if walls is None or not len(walls):
        return True
    a = torch.as_tensor(home_i, dtype=torch.float32); b = torch.as_tensor(spot, dtype=torch.float32)
    pts = a[None] + torch.linspace(0, 1, 16)[:, None] * (b - a)[None]                      # (16, 3)
    o = torch.as_tensor(np.asarray(walls)[:, :10], dtype=torch.float32)
    sd, _ = box_sdf(pts[:, None].expand(-1, len(o), -1), o[None].expand(len(pts), -1, -1))
    return bool((sd > TIP_R * 0.5).all())


def _clear_spot(spot, walls):
    """A spot no wall stands on (MU_REACH_SOLID): a finger can come down to it from above."""
    if walls is None or not len(walls):
        return True
    o = torch.as_tensor(np.asarray(walls)[:, :10], dtype=torch.float32)
    p = torch.as_tensor(spot, dtype=torch.float32)[None, None].expand(1, len(o), -1)
    sd, _ = box_sdf(p, o[None])
    return bool((sd > TIP_R * 0.5).all())


def map_grip(ep: Episode, blk, home, others=None, walls=None):
    """Structure mapping of a felt grip onto a block. The grip's essence (ep.essence: fingers on opposite faces) is
    kept; which of the hand's fingers fill its roles may slip (any two fingers can pinch: Copycat's slippage), and so
    may which pair of opposite faces they take. Chosen so each finger meets its face from its own side (the bearing
    from the block to the finger's home closest to the face's outward normal), never on a face against something
    (others) and never through a wall (walls). blk (16,), home (3, 3) numpy. Returns faces (3,) in the block's frame
    (-1 for fingers not in the grip) and the mapping's cost."""
    core = np.flatnonzero(ep.essence())
    if not len(core):
        return np.full(3, -1), np.inf
    q = blk[6:10] / max(np.linalg.norm(blk[6:10]), 1e-8)
    yaw = math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))
    toward = np.arctan2(home[:, 1] - blk[4], home[:, 0] - blk[3])                               # each finger's side
    want = sorted(int(min((ep.face[i] - ep.face[j]) % 4, (ep.face[j] - ep.face[i]) % 4))
                  for k, i in enumerate(core) for j in core[k + 1:])                            # the relations kept
    blocked = blocked_faces(blk, others)                              # no finger where a wall or a block stands
    best, best_cost = None, np.inf
    for fingers in itertools.permutations(range(3), len(core)):                                 # roles may slip
        for faces in np.ndindex(*([4] * len(core))):
            if any(f in blocked for f in faces):
                continue
            rel = sorted(int(min((faces[a] - faces[b]) % 4, (faces[b] - faces[a]) % 4))
                         for a in range(len(core)) for b in range(a + 1, len(core)))
            if rel != want:
                continue
            cost = sum(abs(wrap(yaw + f * math.pi / 2 - toward[i])) for f, i in zip(faces, fingers))
            if cost >= best_cost:
                continue
            ok = True
            for f, i in zip(faces, fingers):                          # the way to the face must be open
                a_ = yaw + f * math.pi / 2; half = blk[0 + (f % 2)] / 2
                spot = [blk[3] + math.cos(a_) * (half + TIP_R + CLEAR), blk[4] + math.sin(a_) * (half + TIP_R + CLEAR), blk[5]]
                if not (_reachable(home[i], spot, walls) or (REACH_SOLID and _clear_spot(spot, walls))):
                    ok = False; break
            if ok:
                best, best_cost = (fingers, faces), cost
    out = np.full(3, -1)
    if best is not None:
        for i, f in zip(*best):
            out[i] = f
    return out, best_cost


def grip_points(blk, face, lat, hfrac):
    """The grip on blocks: each finger's point on its face and the face's outward normal, world frame.
    blk (B, >= 10), face (B, 3) long in 0..3 (others are treated as face 0), lat / hfrac (B, 3) -> p, n (B, 3, 3)."""
    c, half, q = blk[:, POS], blk[:, SZ] / 2, blk[:, Q] / blk[:, Q].norm(dim=-1, keepdim=True).clamp_min(1e-8)
    side = torch.as_tensor(SIDE, dtype=blk.dtype, device=blk.device)[face.clamp(0, 3)]          # (B, 3, 2)
    perp = torch.stack([-side[..., 1], side[..., 0]], -1)
    hxy = torch.stack([half[:, None, 0], half[:, None, 1]], -1)
    loc_xy = side * hxy + perp * hxy * lat[..., None]
    loc = torch.cat([loc_xy, (hfrac * half[:, None, 2])[..., None]], -1)
    nl = torch.cat([side, torch.zeros_like(side[..., :1])], -1)
    qq = q[:, None].expand(-1, 3, -1)
    return c[:, None] + _rotate(qq, loc), _rotate(qq, nl)


# ------------------------------------------------------------------------------ composition from core knowledge
def subgoals(mov, goals, fix, done_tol=0.01):
    """What must happen, in order, for one world: goals matched to blocks one-to-one (nearest first), supporters
    first (the lower goal), each with whether its goal is supported (place and let go) or in the air (hold it there),
    and the height to carry over anything in the way. mov (N, >= 10), goals (G, >= 10), fix (M, >= 10) as numpy.
    Returns a list of dicts: block, goal position, release, carry_z; goals already met are left out."""
    N, G = len(mov), len(goals)
    if not G or not N:
        return []
    d = np.linalg.norm(mov[None, :, 3:6] - goals[:, None, 3:6], axis=-1)                       # (G, N)
    match, used = {}, set()
    for g, k in sorted(((g, k) for g in range(G) for k in range(N)), key=lambda gk: d[gk]):
        if g not in match and k not in used:
            match[g] = k; used.add(k)
    out = []
    for g in sorted(match, key=lambda g: goals[g, 5]):                                          # the lowest goal first
        k = match[g]; gp = goals[g, 3:6]; gh = goals[g, 2] / 2
        below = [h for h in range(G) if h != g and abs(goals[h, 5] + goals[h, 2] / 2 - (gp[2] - gh)) < 0.01
                 and np.linalg.norm(goals[h, 3:5] - gp[0:2]) < 0.5 * goals[h, 0]]
        supported = gp[2] - gh < 0.01 or bool(below)                                            # on the floor, or on a goal
        tops = [f[5] + f[2] / 2 for f in fix] + [mov[j, 5] + mov[j, 2] / 2 for j in range(N) if j != k]
        carry_z = max([gp[2]] + [t + mov[k, 2] / 2 + 0.02 for t in tops])                       # over whatever stands
        near = [mov[j, 5] + mov[j, 2] / 2 for j in range(N) if j != k and np.linalg.norm(mov[j, 3:5] - mov[k, 3:5]) < 0.15]
        if REACH_SOLID:                                                                       # over a wall too
            near = near + [f[5] + f[2] / 2 for f in fix]
        safe_z = max([mov[k, 5] + mov[k, 2] / 2 + 0.015] + [t + 0.025 for t in near])         # reach over, then down
        gy = float(yaw_of(goals[g, 6:10])) if goals.shape[1] >= 10 else 0.0; sym = top_symmetry(mov[k, 0:3])
        met = bool(np.linalg.norm(mov[k, 3:6] - gp) < done_tol)
        if TURN == 1 and met and mov.shape[1] >= 10:                                         # a goal is a pose
            met = abs(float(turn_left(gy, float(yaw_of(mov[k, 6:10])), sym))) < TURN_TOL
        out.append(dict(block=k, goal=gp.copy(), release=supported, carry_z=float(carry_z), safe_z=float(safe_z),
                        yaw=gy, sym=sym, met=met))
    return [s for s in out if not s["met"]]


# ------------------------------------------------------------------------------------------- acting by events
@dataclass
class Plan:
    """A mapped grip and the subgoal it serves, as tensors over B worlds (or candidates)."""
    face: torch.Tensor        # (B, 3) long: each finger's face, block frame (-1 not in the grip)
    lat: torch.Tensor         # (B, 3)
    hfrac: torch.Tensor       # (B, 3)
    depth: torch.Tensor       # (B,)
    rate: torch.Tensor        # (B,)
    goal: torch.Tensor        # (B, 3)
    carry_z: torch.Tensor     # (B,)
    release: torch.Tensor     # (B,) bool
    block: torch.Tensor       # (B,) long: which movable object
    safe_z: torch.Tensor      # (B,) the height the hand reaches over at (above whatever stands near)
    use: torch.Tensor         # (B, 3) bool: the fingers that grip (those that touched in the felt lift)
    yaw: torch.Tensor         # (B,) the goal's yaw (a goal is a pose: OBS 5.234; used with MU_TURN)
    sym: torch.Tensor         # (B,) how often the block's top repeats as it turns (rad)


def _clip(x, b):
    """x clamped to [-b, b]; b a number or a tensor broadcasting against x."""
    return torch.clamp(x, -b, b) if not torch.is_tensor(b) else torch.maximum(torch.minimum(x, b), -b)


def controller(phase, n_in, plan, blk, tips, home, rest_z, stall=None, speed=None, firm=None, load=None):
    """The fingertip targets (B, 9), the next phase (B,), which tips touch (B, 3) and progress on the phase (B,): the
    same generic rule in reality and in imagination. blk (B, 16) the gripped block now; tips (B, 3, 3); home (B, 3, 3);
    rest_z (B,) the block's resting height; n_in (B,) steps spent in the phase.

    Getting the grasp, the gripping fingers (plan.use: those that touched in the felt lift) go to their spots beside
    the block and close past its faces; fingers not in the grip move up out of the way. Holding, the hand moves from
    where the fingers are while each gripping finger presses into the face it touches: the way a held thing is carried
    (the grip points matter only for getting it).

    The body's manner, set by emotion's risk act (cw_mind3; None: MU-3's habit): speed (B,) scales how fast it reaches,
    lifts, carries and lowers (a move never exceeds STEP), firm (B,) the squeeze. load (B,): the felt weight's hold, an
    upward lead (m) added while a block is borne (lifted, carried, held in the air, lowered): the hand's felt
    shortfall under it, made up in advance, as the hand plans load force from the felt weight (Johansson & Westling
    1984; Flanagan & Wing 1997)."""
    depth = plan.depth if firm is None else plan.depth * firm
    if speed is None:
        c_s, l_xy, l_z, smax = STEP / 2, STEP / 4, STEP / 2, STEP
    else:
        sp = speed.to(tips.dtype)
        c_s = (STEP / 2 * sp).clamp(max=STEP); l_z = c_s
        l_xy = (STEP / 4 * sp).clamp(max=STEP / 2)[:, None]; smax = (STEP * sp.clamp(max=1.0))[:, None, None]
    c_xy = c_s if speed is None else c_s[:, None]
    p, nrm = grip_points(blk, plan.face, plan.lat, plan.hfrac)
    pre = p + nrm * (TIP_R + CLEAR)                                                             # outside each face
    squeeze = p + nrm * (TIP_R - depth[:, None, None])                                          # past each face
    c = blk[:, POS]
    sd, cn = box_sdf(tips, blk[:, None].expand(-1, 3, -1))
    touching = (sd - TIP_R) < TOUCH
    use = plan.use
    free = home + torch.tensor([0.0, 0.0, 0.05], device=tips.device)                           # out of the way
    gap_goal = plan.goal - c
    zero = torch.zeros_like(c[:, 0])
    hfz = c[:, None, 2] + plan.hfrac * blk[:, None, 2] / 2                                      # felt contact heights now
    f_ = plan.face
    opposite = ((((f_[:, :, None] - f_[:, None, :]) % 4) == 2) & use[:, :, None] & use[:, None, :]).any(-1)
    squeeze_w = torch.where(opposite, torch.ones_like(plan.hfrac), torch.full_like(plan.hfrac, 0.2))
    press_xy = -nrm[..., 0:2] * (depth[:, None] * squeeze_w)[..., None]        # an opposite pair squeezes; a finger
                                                                                 # on an adjacent face only steadies
    hold = torch.zeros_like(c[:, 0]) if load is None else load.to(tips.dtype)  # the felt weight's lead, while borne

    def held(dxy, dz, dth=None):
        """A held block is raised and carried with it, never outrun: each gripping finger keeps its felt height on
        the block (plus dz) and moves from where it is horizontally (plus dxy), squeezing into its own face. With dth
        (MU_TURN), the fingers also go round the block's centre by dth, turning it."""
        xy = tips[..., 0:2] + press_xy
        if dth is not None:
            rel = xy - c[:, None, 0:2]; cs, sn = torch.cos(dth)[:, None], torch.sin(dth)[:, None]
            xy = c[:, None, 0:2] + torch.stack([cs * rel[..., 0] - sn * rel[..., 1], sn * rel[..., 0] + cs * rel[..., 1]], -1)
        xy = xy + dxy[:, None]
        return torch.where(use[..., None], torch.cat([xy, (hfz + dz[:, None])[..., None]], -1), free)
    target = tips.clone(); nxt = phase.clone()
    a = phase == APPROACH
    over = pre.clone(); over[..., 2] = torch.maximum(pre[..., 2], plan.safe_z[:, None])        # reach over, then down
    far_xy = (tips[..., 0:2] - pre[..., 0:2]).norm(dim=-1) > 0.012
    reach = torch.where((far_xy & (tips[..., 2] < plan.safe_z[:, None] - 0.005) & (pre[..., 2] < plan.safe_z[:, None]))[..., None],
                        torch.cat([tips[..., 0:2], over[..., 2:3]], -1),                        # first up,
                        torch.where(far_xy[..., None], over, pre))                              # then across, then down
    target = torch.where(a[:, None, None], torch.where(use[..., None], reach, free), target)
    near = torch.where(use, (tips - pre).norm(dim=-1), torch.zeros_like(sd)).max(-1).values
    settled = (n_in >= 12) & (near < 0.04)                     # the real tips stop ~1 cm short of a target below
    nxt = torch.where(a & ((near < 0.012) | settled), torch.full_like(phase, CLOSE), nxt)
    cl = phase == CLOSE
    target = torch.where(cl[:, None, None], torch.where(use[..., None], squeeze, free), target)
    gripped = (touching & use).sum(-1) >= torch.clamp(use.sum(-1), max=2)
    nxt = torch.where(cl & gripped & (n_in >= 3), torch.full_like(phase, LIFT), nxt)
    li = phase == LIFT
    effort = 1.0 + VIGOR * (n_in if stall is None else stall).float()     # vigor grows while it does not come up
    lead = torch.clamp(plan.rate * 2 * effort * (1.0 if speed is None else sp), 0.002, STEP)
    grip = 1.0 + COUPLE * (lead / 0.01)                                   # grip with the load (Johansson & Westling 1984)
    press_xy = press_xy * torch.where(li, grip, torch.ones_like(grip))[:, None, None]
    target = torch.where(li[:, None, None], held(torch.zeros_like(c[:, 0:2]), lead + hold), target)
    hz = torch.where(plan.release, plan.carry_z, plan.goal[:, 2])
    nxt = torch.where(li & (c[:, 2] >= hz - 0.005), torch.full_like(phase, CARRY), nxt)
    ca = phase == CARRY
    left = turn_left(plan.yaw, yaw_of(blk[:, Q]), plan.sym) if TURN else None       # still to turn (a goal is a pose)
    dth = None
    if TURN and TURN_LEAD:                          # (OBS 5.269) the turn's arc at the gripping tips leads them as far
        u = use.to(tips.dtype)                      # as a carry's move does (c_s): c_s / r a step, r their reach
        r = ((tips[..., 0:2] - c[:, None, 0:2]).norm(dim=-1) * u).sum(-1) / u.sum(-1).clamp(min=1.0)
        cap = (c_s if torch.is_tensor(c_s) else torch.full_like(r, c_s)) / r.clamp(min=0.02)
        dth = torch.maximum(torch.minimum(left, cap), -cap)
    elif TURN:
        dth = torch.clamp(left, -TURN_STEP, TURN_STEP)
    push = 1.0 if (not NUDGE or stall is None) else (1.0 + NUDGE * stall.float())[:, None]   # grows while it will
    target = torch.where(ca[:, None, None], held(_clip(gap_goal[:, 0:2] * push, c_xy),        # not slide (MU_NUDGE)
                                                 torch.clamp(_clip(hz - c[:, 2], c_s) + hold, max=STEP), dth), target)
    gxy = gap_goal[:, 0:2].norm(dim=-1)
    there = (gxy < 0.012) | ((gxy < 0.03) & (n_in >= 25))
    if PLACE:                                                                       # where the goal is, then down
        there = (gxy < PLACE_TOL) | ((gxy < 0.012) & (n_in >= PLACE_WAIT)) | ((gxy < 0.03) & (n_in >= PLACE_WAIT + 20))
    if TURN:                                                                        # lowered once turned (or long
        there = there & ((left.abs() < TURN_TOL) | (n_in >= (TURN_WAIT if TURN == 1 else TURN_WAIT2)))   # tried)
    nxt = torch.where(ca & there & plan.release, torch.full_like(phase, LOWER), nxt)            # held goals stay here
    lo = phase == LOWER
    down = plan.goal[:, 2] - c[:, 2]
    down = torch.clamp(down, -l_z, 0.0) if not torch.is_tensor(l_z) else torch.minimum(torch.maximum(down, -l_z),
                                                                                         torch.zeros_like(down))
    target = torch.where(lo[:, None, None], held(_clip(gap_goal[:, 0:2] * push, l_xy), down + hold), target)
    at = gap_goal[:, 0:2].norm(dim=-1) < 0.02
    bottom = c[:, 2] <= plan.goal[:, 2] + 0.004
    let_go = at if not PLACE else (gxy < PLACE_TOL) | (at & (n_in >= PLACE_WAIT))  # (MU_PLACE: corrected at the
    nxt = torch.where(lo & bottom & let_go, torch.full_like(phase, RELEASE), nxt)   # bottom while near, then let go)
    nxt = torch.where(lo & bottom & ~at, torch.full_like(phase, APPROACH), nxt)  # fell
    re = phase == RELEASE
    away = tips + cn * 0.02 + torch.tensor([0.0, 0.0, 0.02], device=tips.device)               # open, then up
    target = torch.where(re[:, None, None], away, target)
    nxt = torch.where(re & (n_in >= 8), torch.full_like(phase, DONE), nxt)
    target = torch.where((phase == DONE)[:, None, None], tips, target)
    step = _clip(target - tips, smax)
    metric = torch.where(a, -near,                                                              # progress on the phase:
             torch.where(cl, (touching & use).float().sum(-1) * 0.01,                            # nearer the grip, more
             torch.where(li, c[:, 2],                                                            # fingers on, higher,
             torch.where(ca, -gap_goal.norm(dim=-1) - (TURN_W * left.abs() if TURN else 0.0),    # nearer the goal,
             torch.where(lo, -(plan.goal[:, 2] - c[:, 2]).abs() - (gxy if PLACE else 0.0), zero)))))   # lower (and
                                                                                                 # nearer, MU_PLACE)
    return (tips + step).reshape(-1, 9), nxt, touching, metric


# ------------------------------------------------------------------------------------------------- imagination
@torch.no_grad()
def imagine(wm, hand, mov, fix, tips, home, plan, H=60, speed=None, firm=None, load=None, spread=False):
    """Run the controller in the learned world (and hand) models for H steps from the present, for B candidates.
    Returns the gripped block's final distance to its goal (B,), whether it lifted (B,), and the last phase (B,); with
    spread, also how much the world model's members disagree about where the block goes (B,; m): the root of the
    summed variance of their predicted steps (emotion's risk act weighs it, cw_mind3). speed, firm, load: the body's
    manner (controller)."""
    B = mov.shape[0]; idx = torch.arange(B, device=mov.device)
    m, t = mov.clone(), tips.clone()
    phase = torch.zeros(B, dtype=torch.long, device=mov.device); n_in = torch.zeros_like(phase)
    rest_z = m[idx, plan.block, 5].clone(); lifted = torch.zeros(B, dtype=torch.bool, device=mov.device)
    var = torch.zeros(B, device=mov.device)
    for _ in range(H):
        blk = m[idx, plan.block]
        tgt, nxt, _, _ = controller(phase, n_in, plan, blk, t, home, rest_z, speed=speed, firm=firm, load=load)
        cmd = tgt - t.reshape(B, 9)
        dt = hand(m, fix, t, cmd).mean(0) if hand is not None else cmd.view(B, 3, 3)
        d = wm(m, fix, t, cmd)
        if spread and d.shape[0] > 1:
            var += d[:, idx, plan.block, 0:3].var(0).sum(-1)
        m = step_objects(m, d.mean(0)); t = t + dt
        if hand is None:                                  # no learned hand: fingertips at least stop at surfaces
            t = solid(t, m, TIP_R)
        n_in = torch.where(nxt == phase, n_in + 1, torch.zeros_like(n_in)); phase = nxt
        lifted |= m[idx, plan.block, 5] > rest_z + LIFTOFF
    dist = (m[idx, plan.block, 3:6] - plan.goal).norm(dim=-1)
    return (dist, lifted, phase, var.sqrt()) if spread else (dist, lifted, phase)


# ------------------------------------------------------------------------------------------------------ the mind
class Thinker:
    """MU-3 acting in E worlds: per world, the next subgoal from core knowledge, candidate grips recalled by analogy
    and mapped, the best imagined one acted by events; surprise and frustration steer re-thinking."""

    def __init__(self, wm, hand, memory: Memory, E, device="cpu", n_recall=4, n_vary=3, H=60, rng=None,
                 patience=40, imagine_on=True, hold_i=None, tilt_grip=None):
        self.wm, self.hand, self.memory, self.E, self.dev = wm, hand, memory, E, device
        self.imagine_hand = None   # (OBS 5.283) the hand imagination uses, if not the body's: grasping play's
        self.judge = None          # (ADR-E87, OBS 5.284) the felt judge (cw_judge.Judge): it chooses the grip
        self.n_recall, self.n_vary, self.H, self.patience, self.imagine_on = n_recall, n_vary, H, patience, imagine_on
        self.rng = rng or np.random.default_rng(0)
        self.T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        # hold_i > 0: a borne block's weight is felt and made up for: how far the gripping fingertips fall short of
        # their commands while they lift, carry or lower it, learned at rate hold_i (an online internal model of the
        # load: Wolpert, Miall & Kawato 1998; OBS 5.156: heavier blocks rose 12 cm in picking but never neared their
        # goal; vigor resets with every bit of progress and the carry's lead is capped at 1 cm). tilt_grip: a held
        # block twisting in the grip squeezes it harder, as a slip does (grip force rises with tangential torque:
        # Kinoshita et al. 1997). Both off: MU-3 v8. With hold_i, holding a block at a goal in the air is the task
        # done, not a stall (v8 grew frustrated there, thought again, found nothing to do and stopped squeezing).
        self.hold_i = float(os.environ.get("MU3_HOLD_I", "0")) if hold_i is None else float(hold_i)
        self.tilt_grip = bool(int(os.environ.get("MU3_TILT_GRIP", "0"))) if tilt_grip is None else bool(tilt_grip)

    def reset(self, ob):
        E = self.E
        self.home = self.T(ob["tips"]).clone()                                                  # the hand at rest
        self.home_np = np.asarray(ob["tips"], np.float32).copy()
        self.plan = None; self.phase = torch.zeros(E, dtype=torch.long, device=self.dev)
        self.n_in = torch.zeros_like(self.phase); self.rest_z = torch.zeros(E, device=self.dev)
        self.temperature = np.zeros(E); self.frustration = np.zeros(E); self.surprise = np.zeros(E)
        self.best_dist = np.full(E, -np.inf); self.stall = np.zeros(E, int); self.attempts = np.zeros(E, int)
        self.first_try = np.full(E, -1.0); self.lifted_once = np.zeros(E, bool); self.idle = np.zeros(E, bool)
        self.rose = np.zeros(E, bool)                                    # this attempt's block has risen
        self.lost = np.zeros(E, int)                                     # steps a gripping finger has been off
        self.felt_depth = {}                                             # (world, block) -> the squeeze it needed
        self.light = {}; self.eased_to = [None] * E                    # (MU_GRIP_MEMORY) the lightest that held
        self.gut = {}                                                    # (world, block) -> {grip (faces): how badly it
                                                                         # went}: the drops it felt (Damasio)
        self.load = np.zeros(E)                                          # the felt weight's lead while borne (hold_i)
        self.felt_load = {}                                              # (world, block) -> the lead its weight needed
        self.prev_dz = np.zeros((E, 3)); self.prev_tz = None              # last step's commanded rise and tip heights
        self.tilted = np.zeros(E, bool)                                  # the held block is twisting in the grip now
        self.prev_rel = [None] * E                                       # the block's height in the grip (MU_GRIP_REFLEX)
        self.lift_xy = [None] * E                                        # (MU_LIFT_STRAIGHT) where each lift began
        self.tilt_steps = np.zeros(E, int)                               # (MU_TILT_EASE) steps twisted in the grip
        self.slide_top = [None] * E; self.ease_floor = np.full(E, EASE_FLOOR)   # (MU_GRIP_SLIDE) its highest since the
        self.still_depth = np.zeros(E); self.sliding = np.zeros(E, bool)  # squeeze last rose; the squeeze a slip or sink
                                                                         # left; the squeeze that last held it still; and
                                                                         # whether it is sliding now
        self.support = np.full(E, -1); self.sinks = np.zeros(E, int)      # (MU_GRIP_RECRUIT) the finger bearing it
        self.tilt = np.zeros(E)                                          # how far it is from lying level (degrees)
        self.expect = np.zeros(E); self.unc = np.zeros(E)                # the adopted plan's imagined end distance and
                                                                         # its members' disagreement
        self.imagined = np.zeros(E)                                      # imagined member-steps, all thought so far
        self.chosen = [None] * E                                         # each world's adopted candidate
        self.max_rise = np.zeros(E); self.held_steps = np.zeros(E, int); self.near_goal = np.full(E, np.inf)
        self.events = [[] for _ in range(E)]

    # The knobs emotion turns (cw_mind3.Mind3); here, MU-3's habit.
    def _tier(self, w):
        """How widely and far world w thinks: analogs recalled, variants of each, steps imagined."""
        return self.n_recall, self.n_vary, self.H

    def _manner(self, ws):
        """The body's manner for worlds ws (array): speed, firm (controller) and risk (the weight of the members'
        disagreement in choosing), as arrays over ws, or None for the habit."""
        return None, None, None

    def _plast(self, w):
        """How strongly world w writes what it feels now (a slip's squeeze, a drop's bad gut)."""
        return 1.0

    def _may_rethink(self, w):
        """Whether frustration may make world w think again now (a mind that holds its plan may not)."""
        return True

    def _story_gut(self, w, s, cand):
        """Extra felt valence for a candidate grip of world w on subgoal s, from what memory felt (mu_mind): none here."""
        return 0.0

    def _grip_bias(self, w):
        """A shift of the analog's grip for world w (height, squeeze in m), from a remembered way out (mu_gut): none."""
        return 0.0, 0.0

    def _fast_choice(self, ws, rows):
        """{world: row} for worlds whose gut is sure enough to act without imagining (mu_gut): none here."""
        return {}

    def _taught(self, ws, rows, score, imagined):
        """What imagination concluded about each candidate (score, lower is better), for the gut to learn: unused."""
        return None

    def think(self, ob, worlds):
        """Choose a grip for each world in `worlds`: its next subgoal, recalled episodes mapped onto its block (varied
        by the temperature), each imagined; the best acted. Worlds with nothing left to do go idle."""
        mov, fix, gl, tips = ob["movable"], ob["fixed"], ob["goal"], ob["tips"]
        rows = []
        for w in worlds:
            sg = subgoals(mov[w], gl[w], fix[w])
            if not sg:
                self.idle[w] = True; continue
            n_recall, n_vary, _ = self._tier(w)
            s = sg[0]; eps = self.memory.recall(mov[w, s["block"], 0:3], k=n_recall, temperature=self.temperature[w],
                                                task=getattr(self, "task", None))      # (MU_RECALL_TASK: its practice)
            if not eps:
                self.idle[w] = True; continue
            for ep in eps:
                others = np.concatenate([fix[w][:, :10], np.delete(mov[w], s["block"], 0)[:, :10]], 0)
                face, cost = map_grip(ep, mov[w, s["block"]], self.home_np[w], others, walls=others)
                if not np.isfinite(cost):
                    continue
                b_ = mov[w, s["block"]]; q_ = b_[6:10] / max(np.linalg.norm(b_[6:10]), 1e-8)
                yaw_ = math.atan2(2 * (q_[3] * q_[2] + q_[0] * q_[1]), 1 - 2 * (q_[1] ** 2 + q_[2] ** 2))
                on_way = np.concatenate([others, b_[None, :10]], 0) if REACH_SOLID else others   # (the thing itself)
                direct = all(_reachable(tips[w, i], [b_[3] + math.cos(yaw_ + f * math.pi / 2) * (b_[0 + f % 2] / 2 + TIP_R + CLEAR),
                                                     b_[4] + math.sin(yaw_ + f * math.pi / 2) * (b_[0 + f % 2] / 2 + TIP_R + CLEAR), b_[5]], on_way)
                             for i, f in enumerate(face) if f >= 0)
                safe = -1.0 if direct else s["safe_z"]                   # reach over only what is in the way
                core = ep.essence()
                h0 = float(np.clip(ep.hfrac[core].mean(), 0.2, 0.5))      # a pinched block hangs from the line
                dh, dd = self._grip_bias(w)                               # a remembered way out (mu_gut): none here
                h0 = float(np.clip(h0 + dh, 0.15, 0.6)) if dh else h0
                for v in range(n_vary + 1):                                # between the fingers: keep it level,
                    tau = self.temperature[w] * (v > 0) + 0.15 * (v > 0)  # above the middle, through the centre
                    hv = float(np.clip(h0 + self.rng.normal(0, 0.15 * tau), 0.15, 0.6))   # line (OBS 5.154)
                    rows.append((w, s, dict(face=face, lat=np.clip(self.rng.normal(0, 0.1 * tau, 3), -0.3, 0.3),
                                            hfrac=np.full(3, hv),
                                            depth=float(np.clip((ep.depth + dd) * math.exp(self.rng.normal(0, 0.3 * tau)), 0.003, 0.03)),
                                            rate=float(np.clip(ep.rate * math.exp(self.rng.normal(0, 0.3 * tau)), 0.001, STEP)),
                                            use=face >= 0, safe_z=safe,
                                            valence=ep.valence() - 0.5 * self.gut.get((w, s["block"]), {}).get(
                                                tuple(int(x) for x in face), 0.0), source=ep.source)))
                    rows[-1][2]["valence"] += self._story_gut(w, s, rows[-1][2])
        if not rows:
            return
        P = self._plan([r[2] for r in rows], [r[1] for r in rows])
        ws = np.array([r[0] for r in rows])
        dist = np.zeros(len(rows)); unc = np.zeros(len(rows))
        fast = self._fast_choice(ws, rows)                                # worlds the gut decides alone (mu_gut)
        slow = np.array([w not in fast for w in ws])
        if self.imagine_on and self.wm is not None:
            T = self.T
            speed, firm, risk = self._manner(ws); risk = caution_risk(risk, len(ws))
            score = np.zeros(len(rows))
            Hs = np.array([self._tier(w)[2] for w in ws])
            for H in np.unique(Hs[slow]):                                 # each depth of thought imagined together
                j = np.flatnonzero((Hs == H) & slow); jt = torch.as_tensor(j, device=self.dev)
                Pj = Plan(*[getattr(P, f)[jt] for f in Plan.__dataclass_fields__])
                sub = lambda x: None if x is None else T(x[j])
                weigh = risk is not None and bool(np.any(risk[j] != 0))
                ih = self.imagine_hand if getattr(self, "imagine_hand", None) is not None else self.hand
                out = imagine(self.wm, ih, T(ob["movable"][ws[j]]), T(ob["fixed"][ws[j]]), T(ob["tips"][ws[j]]),
                              self.home[torch.as_tensor(ws[j], device=self.dev)], Pj, H=int(H), speed=sub(speed),
                              firm=sub(firm), load=T(self.load[ws[j]]) if self.hold_i > 0 else None, spread=weigh)
                d_, lifted = out[0], out[1]
                gut = torch.as_tensor([rows[k][2]["valence"] for k in j], device=self.dev)
                sc = imagined_score(d_, lifted, gut, Pj.depth)                         # imagined progress + gut
                if weigh:                                         # the bold seek what the models disagree on, the
                    sc = sc + T(risk[j]) * out[3]                 # cautious avoid it (MU v4's risk act)
                    unc[j] = out[3].cpu().numpy()
                score[j] = sc.cpu().numpy(); dist[j] = d_.cpu().numpy()
                np.add.at(self.imagined, ws[j], int(H) * getattr(self.wm, "K", 1))
        else:
            score = -np.array([r[2]["valence"] for r in rows]) + self.rng.uniform(0, 1e-3, len(rows))
        task_ = getattr(self, "task", "") or ""
        if getattr(self, "judge", None) is not None and self.judge.knows(task_):   # (ADR-E87) which way of holding
            from step1.external import cw_judge as CJ                         # works here, known from tries: the
            val = self.judge.value(task_, [CJ.features(ob["movable"][r[0]], self.home_np[r[0]], r[2], r[1])   # judge
                                           for r in rows])                    # chooses; imagination breaks its ties
            score = -val + 1e-3 * score
        self._taught(ws, rows, score, slow & bool(self.imagine_on and self.wm is not None))
        for w in np.unique(ws):
            i = fast[w] if w in fast else int(np.flatnonzero(ws == w)[np.argmin(score[ws == w])])
            self._adopt(w, P, i, ob)
            self.expect[w], self.unc[w] = dist[i], unc[i]
            self.chosen[w] = dict(rows[i][2], subgoal=rows[i][1])           # what was chosen, and from which analog

    def _plan(self, ps, sgs):
        T = self.T
        return Plan(face=torch.as_tensor(np.array([p["face"] for p in ps]), dtype=torch.long, device=self.dev),
                    lat=T([p["lat"] for p in ps]), hfrac=T([p["hfrac"] for p in ps]),
                    depth=T([p["depth"] for p in ps]), rate=T([p["rate"] for p in ps]),
                    goal=T([s["goal"] for s in sgs]), carry_z=T([s["carry_z"] for s in sgs]),
                    release=torch.as_tensor([s["release"] for s in sgs], device=self.dev),
                    block=torch.as_tensor([s["block"] for s in sgs], dtype=torch.long, device=self.dev),
                    safe_z=T([p["safe_z"] for p in ps]),
                    use=torch.as_tensor(np.array([p["use"] for p in ps]), dtype=torch.bool, device=self.dev),
                    yaw=T([s.get("yaw", 0.0) for s in sgs]), sym=T([s.get("sym", math.pi / 2) for s in sgs]))

    def _adopt(self, w, P, i, ob):
        if hasattr(self, "support"):                                # a new grip: no finger bears it yet
            self.support[w] = -1; self.sinks[w] = 0
        if self.plan is None:                                       # a plan for every world, filled as chosen
            z = lambda x: x[:1].expand(self.E, *x.shape[1:]).clone()
            self.plan = Plan(*[z(getattr(P, f)) for f in Plan.__dataclass_fields__])
        for f in Plan.__dataclass_fields__:
            getattr(self.plan, f)[w] = getattr(P, f)[i]
        self.phase[w] = APPROACH; self.n_in[w] = 0
        key = (w, int(P.block[i]))
        self.plan.depth[w] = start_depth(float(self.plan.depth[w]), key, self.felt_depth,   # one slip is enough: grip
                                         getattr(self, "light", None) if GRIP_MEMORY else None)   # as firmly as it
                                                                          # needed (and, remembered, no harder)
        self.load[w] = self.felt_load.get(key, 0.0)                      # and hold it as heavy as it felt
        self.rest_z[w] = float(ob["movable"][w, int(P.block[i]), 5])
        self.best_dist[w] = -np.inf; self.stall[w] = 0; self.attempts[w] += 1; self.idle[w] = False
        self.rose[w] = False; self.tilted[w] = False
        if hasattr(self, "prev_rel"):
            self.prev_rel[w] = None
        if hasattr(self, "slide_top"):                                   # (MU_GRIP_SLIDE) a new grip, felt afresh
            self.slide_top[w] = None; self.ease_floor[w] = EASE_FLOOR; self.still_depth[w] = 0.0; self.sliding[w] = False
        if hasattr(self, "lift_xy"):                                     # (MU_LIFT_STRAIGHT) a new grip, a new lift
            self.lift_xy[w] = None

    def act(self, ob):
        """Fingertip targets (E, 9) for this step; thinks first where there is no plan, where a subgoal was met, or
        where frustration peaked."""
        E = self.E
        if self.plan is None:
            self.think(ob, list(range(E)))
        else:
            again = [w for w in range(E) if not self.idle[w] and int(self.phase[w]) == DONE]
            if again:
                self.think(ob, again)
        if self.plan is None:
            return np.asarray(ob["tips"]).reshape(E, 9).astype(np.float32)
        T = self.T; idx = torch.arange(E, device=self.dev)
        blk = T(ob["movable"])[idx, self.plan.block]; tips = T(ob["tips"])
        speed, firm, _ = self._manner(np.arange(E))
        tgt, nxt, touching, metric = controller(self.phase, self.n_in, self.plan, blk, tips, self.home, self.rest_z,
                                                stall=torch.as_tensor(self.stall, device=self.dev),
                                                speed=None if speed is None else T(speed),
                                                firm=None if firm is None else T(firm),
                                                load=T(self.load) if self.hold_i > 0 else None)
        if self.hand is not None:                         # knowing its body: where would these commands leave the
            with torch.no_grad():                          # tips? correct the height by the predicted shortfall
                m_, f_ = T(ob["movable"]), T(ob["fixed"])
                got = tips + self.hand(m_, f_, tips, tgt - tips.reshape(E, 9)).mean(0)
                short = (tgt.view(E, 3, 3) - got)[..., 2].clamp(-0.01, 0.01)
                tgt = (tgt.view(E, 3, 3) + torch.stack([torch.zeros_like(short), torch.zeros_like(short), short], -1)).reshape(E, 9)
        if RECRUIT and hasattr(self, "support") and (self.support >= 0).any():   # (MU_GRIP_RECRUIT) the finger
            tg = tgt.view(E, 3, 3).clone(); tp = np.asarray(ob["tips"], float); bl = blk.cpu().numpy()   # bearing
            for w in np.flatnonzero(self.support >= 0):                              # a sinking block from below
                f = int(self.support[w])
                if int(self.phase[w]) in (LIFT, CARRY):
                    aim = support_point(bl[w], tp[w, f], self.home_np[w, f])
                    tg[w, f] = T(tp[w, f] + np.clip(aim - tp[w, f], -STEP, STEP))
            tgt = tg.reshape(E, 9)
        if LIFT_GUIDE:                                            # (OBS 5.276) a lift toward a goal in the air goes
            ph_ = self.phase.cpu().numpy(); c_ = blk[:, POS].cpu().numpy()    # toward it across (nothing to clear)
            use_ = self.plan.use.cpu().numpy(); rel_ = self.plan.release.cpu().numpy(); g_ = self.plan.goal.cpu().numpy()
            tg = tgt.view(E, 3, 3).clone()
            for w in range(E):
                if int(ph_[w]) == LIFT and not self.idle[w] and not bool(rel_[w]):
                    corr = T(straight_lift(g_[w, 0:2], c_[w, 0:2]))
                    for f in np.flatnonzero(use_[w]):
                        tg[w, f, 0:2] = tg[w, f, 0:2] + corr
            tgt = tg.reshape(E, 9)
        if LIFT_STRAIGHT and hasattr(self, "lift_xy"):           # (OBS 5.273) a lift goes straight up: the gripping
            ph_ = self.phase.cpu().numpy(); c_ = blk[:, POS].cpu().numpy()    # fingers bring a drifting block back
            use_ = self.plan.use.cpu().numpy(); tg = tgt.view(E, 3, 3).clone()  # over where its lift began
            for w in range(E):
                if int(ph_[w]) == LIFT and not self.idle[w]:
                    if self.lift_xy[w] is None:
                        self.lift_xy[w] = c_[w, 0:2].copy()
                    corr = T(straight_lift(self.lift_xy[w], c_[w, 0:2]))
                    for f in np.flatnonzero(use_[w]):
                        tg[w, f, 0:2] = tg[w, f, 0:2] + corr
                else:
                    self.lift_xy[w] = None
            tgt = tg.reshape(E, 9)
        self._feel(ob, blk, nxt, touching, metric)
        self.prev_tz = np.asarray(ob["tips"])[..., 2].copy()                    # what was commanded, to feel how far
        self.prev_dz = tgt.view(E, 3, 3)[..., 2].cpu().numpy() - self.prev_tz   # the hand falls short of it
        tgt = tgt.cpu().numpy()
        tgt[self.idle] = np.asarray(ob["tips"]).reshape(E, 9)[self.idle]
        return tgt.astype(np.float32)

    def _feel(self, ob, blk, nxt, touching, metric):
        """Events and emotion: lift-off, slips and drops (squeeze harder, or start again), progress on the present
        phase (a phase done is progress), frustration when it stalls. Held, a block's weight is felt (hold_i) and its
        twist squeezes (tilt_grip). Each felt write is as strong as _plast says."""
        c = blk[:, POS].cpu().numpy(); goal = self.plan.goal.cpu().numpy(); ph = nxt.cpu().numpy()
        mt = metric.cpu().numpy(); cur = self.phase.cpu().numpy()
        dist = np.linalg.norm(c - goal, axis=-1); rest = self.rest_z.cpu().numpy()
        q = blk[:, Q].cpu().numpy(); q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
        qx, qy, qz, qw = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        vert = np.abs(np.stack([2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)], -1))
        self.tilt = np.degrees(np.arccos(np.clip(vert.max(-1), -1.0, 1.0)))   # off level on any face, whatever its yaw
        tz = np.asarray(ob["tips"])[..., 2]                                               # the fingertips' heights now
        for w in range(self.E):
            if self.idle[w]:
                continue
            up = c[w, 2] > rest[w] + LIFTOFF
            self.max_rise[w] = max(self.max_rise[w], c[w, 2] - rest[w]); self.held_steps[w] += int(c[w, 2] > rest[w] + 0.03)
            self.near_goal[w] = min(self.near_goal[w], dist[w])
            if up and not self.lifted_once[w]:
                self.lifted_once[w] = True; self.events[w].append("lift-off")
            p = int(ph[w]); key = (w, int(self.plan.block[w]))
            gripping = self.plan.use[w]
            off = p in (LIFT, CARRY, LOWER) and bool(((~touching[w]) & gripping).any())
            self.lost[w] = self.lost[w] + 1 if off else 0
            if self.lost[w] == 2:                                                              # a slip: squeeze a little
                self.plan.depth[w] = min(float(self.plan.depth[w]) + slip_step(float(self.plan.depth[w]), self._plast(w)), 0.025)   # harder, and
                self.felt_depth[key] = max(self.felt_depth.get(key, 0.0), float(self.plan.depth[w]))  # remember it
                self.surprise[w] += 1; self.events[w].append("slip")
                if SLIDE and hasattr(self, "ease_floor"):                # (OBS 5.266) not eased below it again
                    self.ease_floor[w] = max(self.ease_floor[w], float(self.plan.depth[w]))
            twist = p in (LIFT, CARRY) and self.tilt[w] > 20 and self.rose[w]  # it swings out of the grip: felt
            if twist:
                self.surprise[w] += 1; self.events[w].append("tilt")
                if self.tilt_grip and not self.tilted[w]:                     # torque raises the grip, as a slip does
                    self.plan.depth[w] = min(float(self.plan.depth[w]) + 0.001 * self._plast(w), 0.025)
                    self.felt_depth[key] = max(self.felt_depth.get(key, 0.0), float(self.plan.depth[w]))
            if TILT_EASE and hasattr(self, "tilt_steps"):               # (OBS 5.277) a block twisting in the grip is
                self.tilt_steps[w] = self.tilt_steps[w] + 1 if twist else 0   # held lighter, not harder: this body's
                if twist and self.tilt_steps[w] % EASE_EVERY == 0 and float(self.plan.depth[w]) > EASE_FLOOR:   # fingers
                    self.plan.depth[w] = max(float(self.plan.depth[w]) - 0.001 * self._plast(w), EASE_FLOOR)   # twist
                    self.events[w].append("tilt-ease")                                   # what they over-squeeze
            self.tilted[w] = twist
            g_ = gripping.cpu().numpy() & touching[w].cpu().numpy()
            if REFLEX:                                                   # sinking in the grip: squeezed harder at once
                if p in (LIFT, CARRY, LOWER) and self.rose[w] and g_.any():
                    rel = float(c[w, 2] - tz[w][g_].mean())
                    d_, sank = sink_squeeze(self.prev_rel[w], rel, float(self.plan.depth[w]), self._plast(w))
                    if SLIDE and hasattr(self, "slide_top"):                 # (OBS 5.266) or slowly, since it last rose
                        top = rel if self.slide_top[w] is None else max(self.slide_top[w], rel)
                        if top - rel <= STILL_TOL:                           # the squeeze that holds it still
                            self.still_depth[w] = float(self.plan.depth[w])
                        if not sank:
                            d_, sank = slide_squeeze(top, rel, float(self.plan.depth[w]), float(self.still_depth[w]),
                                                     self._plast(w))
                        self.slide_top[w] = rel if sank else top
                        self.sliding[w] = (not sank) and top - rel > STILL_TOL   # not loosened while it slides
                        if sank:                                             # held this firmly from now on
                            self.ease_floor[w] = max(self.ease_floor[w], d_)
                    if sank:
                        self.plan.depth[w] = d_; self.felt_depth[key] = max(self.felt_depth.get(key, 0.0), d_)
                        self.surprise[w] += 1; self.events[w].append("sink")
                        if RECRUIT and hasattr(self, "support"):             # it keeps sinking: the free
                            self.sinks[w] += 1                                  # finger comes to bear it
                            free = [f for f in range(3) if not bool(self.plan.use[w, f])]
                            if self.sinks[w] >= RECRUIT_AFTER and self.support[w] < 0 and free:
                                self.support[w] = free[0]; self.events[w].append("recruit")
                    self.prev_rel[w] = rel
                else:
                    self.prev_rel[w] = None
                    if hasattr(self, "slide_top"):
                        self.slide_top[w] = None; self.sliding[w] = False
            if (self.hold_i > 0 and self.prev_tz is not None and int(cur[w]) in (LIFT, CARRY, LOWER) and g_.any()
                    and self.lost[w] == 0):                          # borne: feel how far the hand falls short, and
                short = float((self.prev_dz[w] - (tz[w] - self.prev_tz[w]))[g_].mean())   # make it up from now on
                self.load[w] = float(np.clip(self.load[w] + self.hold_i * (short - self.load[w]), 0.0, STEP))
                self.felt_load[key] = self.load[w]
            fell = p in (LIFT, CARRY) and self.rose[w] and not up and self.lost[w] >= 3   # back down, let go
            if fell:                                                                             # dropped: start again
                ph[w] = APPROACH; self.surprise[w] += 1; self.frustration[w] += 1; self.events[w].append("drop")
                g = self.gut.setdefault(key, {}); f = tuple(int(x) for x in self.plan.face[w].tolist())
                g[f] = g.get(f, 0.0) + self._plast(w)                    # a bad feeling about that grip (Damasio)
                self.rose[w] = False
            self.rose[w] |= bool(up and p in (LIFT, CARRY))
            keep = holding_is_the_task(self.hold_i, REFLEX, p, bool(self.plan.release[w]), dist[w])
            if int(ph[w]) != int(cur[w]) or mt[w] > self.best_dist[w] + 0.002 or keep:      # progress (holding a
                if GRIP_MEMORY and hasattr(self, "eased_to") and self.eased_to[w] is not None and p in (CARRY, LOWER) \
                        and int(ph[w]) == int(cur[w]) and not keep:      # eased, and the block came: remembered
                    remember_light(self.light, self.felt_depth, key, self.eased_to[w]); self.eased_to[w] = None
                self.best_dist[w] = -np.inf if int(ph[w]) != int(cur[w]) else mt[w]; self.stall[w] = 0  # goal held in
                self.frustration[w] = max(self.frustration[w] - 0.05, 0)                   # the air is its task)
            else:
                self.stall[w] += 1
                if EASE and p in (CARRY, LOWER) and self.rose[w] and not (SLIDE and hasattr(self, "sliding")
                                                                       and self.sliding[w]):   # it will not come: lighter
                    d_, eased = ease_squeeze(self.stall[w], float(self.plan.depth[w]), self._plast(w),
                                             float(self.ease_floor[w]) if SLIDE and hasattr(self, "ease_floor") else EASE_FLOOR)
                    if eased:
                        self.plan.depth[w] = d_; self.events[w].append("ease")
                        if hasattr(self, "eased_to"):
                            self.eased_to[w] = d_
            if self.stall[w] >= self.patience:                                                  # no progress: frustration
                self.frustration[w] += 1; self.stall[w] = 0; self.events[w].append("stuck")
                self.temperature[w] = min(1.0, 0.25 * self.frustration[w])                     # the temperature of thought
                raised = HOLD_ON and self.rose[w] and p in (LIFT, CARRY)                        # (OBS 5.274)
                if self._may_rethink(w) and not raised:
                    ph[w] = DONE                                                                 # think again
                else:
                    self.events[w].append("persist")                                             # or hold on
            if p == DONE and self.first_try[w] < 0:
                self.first_try[w] = float(dist[w] < 0.02)
        nxt = torch.as_tensor(ph, device=self.dev)
        self.n_in = torch.where(nxt == self.phase, self.n_in + 1, torch.zeros_like(self.n_in)); self.phase = nxt
