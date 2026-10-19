"""MU-3 with a body and emotion grown from it (ADR-E57; math/18 §2.6, §2.8). MU is Dawit Chun's idea.

MU v4's body, feeling and mental acts (cw_mu4; leaving the habit only on sure evidence bought +0.055 on pushing,
OBS 5.149) steer MU-3's thinking and acting (cw_think). It is the same robot, so it has the same body:
- energy, spent by effort and by thought and fed by success;
- wear, from squeezing too hard;
- death.

The feeling is of the same kind: a recurrent system with an 8-dim bottleneck z. It is trained only to forecast that
body (drive at 1/10/50/250 steps, wear onsets, death), and its forecast is factorized over six mental acts. It is
grown anew in MU-3's own life: what each knob does is learned from MU-3's own experiments, never carried over from
MU v4, whose knobs turned other things.

Every 10 steps MU-3 chooses its acts. The knobs are designed, as neuromodulator systems are; when to turn them is
learned:
  think   how widely and how far it thinks the next time it thinks: 2 analogs x 1 variant, 30 steps imagined | 4 x 3,
          60 (the habit) | 8 x 5, 100. Thought costs energy per imagined member-step, as in MU v4.
  risk    bold | neutral | cautious.
          - Bold seeks the plans its world models disagree on, and moves fast with a light squeeze.
          - Cautious avoids those plans, and moves slowly with a firm squeeze (defensive states raise force:
            Coombes et al. 2006; threat slows and stiffens movement: Carpenter et al. 2001).
  plast   calm | fast: how strongly it writes what it feels now (the squeeze a slip needed, the bad gut of a drop);
          arousal sets the learning rate (Behrens et al. 2007; McGaugh 2004).
  commit  free | hold: holding, frustration does not make it think again; it keeps at its plan.
  social  silent | call: one look to the parent, who may not be there; a call costs energy.
  jump    stay | let go: think again now, hotter (the MU jump as a chosen act; disengagement in the tonic mode of
          Aston-Jones & Cohen 2005).
The habit [1, 1, 0, 0, 0, 0] is MU-3 v8 exactly, so the fixed arm is MU-3 as it was. Emotion leaves it only where its
forecasts are sure (safe kappa: Laroche et al. 2019).

The feeling reads MU v4's inputs, using MU-3's equivalents where the two minds differ:
- the body and touch: energy, wear (3), fingertip forces (3 in all, 3 on objects), the energy's change;
- surprise: the hand model's and the world model's error beyond their own spread;
- progress: how much farther the block is than imagined;
- the plan's unsureness: how much its world-model members disagree;
- memory: the bad gut of this block's grips, the squeeze it needed, the last write's strength, whether it is known;
- the acts in force.
Then MU-3's phase of action (7) and the events it felt (slip, twist, drop, stuck). Last, as in MU v4: the parent's
message, whether someone is there, and age.
"""
from __future__ import annotations

import numpy as np
import torch

from step1.external import cw_mu4 as M4
from step1.external import cw_think as TK
from step1.external import cw_objworld as OW
from step1.external.cw_mu import TIP

THINK3 = [(2, 1, 30), (4, 3, 60), (8, 5, 100)]       # analogs recalled, variants of each, steps imagined
SPEED = np.array([1.4, 1.0, 0.7])                     # how fast it reaches, lifts and carries: bold, neutral, cautious
FIRM = np.array([0.8, 1.0, 1.25])                     # how hard it squeezes
RISK_W = 1.0                                          # the members' disagreement (m) in a plan's imagined end (m)
PLAST3 = [1.0, 2.0]                                   # how strongly a felt event is written: calm, fast
JUMP_HEAT = 0.25                                      # letting go warms thought, as one frustration does
EVENTS = ("slip", "tilt", "drop", "stuck")
X_EXTRA = M4.NX - 3                                   # MU-3's own inputs start after the acts (MU v4's first 33)
NX3 = M4.NX + len(TK.PHASES) + len(EVENTS)            # 47: present stays second last, age last (train_affect)
SUR_FLOOR = 0.09                                      # the models' own error, (0.3 of a step's scale)^2: they
                                                      # explain 78-96% of held-out motion (OBS 5.152)


def tip_obs(tips):
    """Fingertips (E, 3, 3) where MU v4's Body reads them (cw_mu.TIP), so the same body runs on any task's layout."""
    tips = np.asarray(tips, np.float32)
    O = np.zeros((len(tips), TIP.stop), np.float32); O[:, TIP] = tips.reshape(-1, 9)
    return O


class TestBody(M4.Body):
    """The body in benchmark tests: felt, never obeyed. The hand is CausalWorld's, as the published agents' hand is: a
    worn finger is not weakened and a starved body still moves. So the benchmark measures the mind, while the body
    still feels every effort, squeeze and success, which is what emotion grew on."""

    def execute(self, O, A):
        return np.asarray(A, np.float32)

    def step(self, *a, **k):
        out = M4.Body.step(self, *a, **k)
        self.alive[:] = True
        return out


def surprise(d, y, scale, floor=SUR_FLOOR):
    """MU v4's surprise: the log of the members' mean error over their spread plus the model's own error, in units
    of each component's scale. d (K, E, ...) predicted changes, y (E, ...) the real change -> (E,)."""
    s = scale.to(d.dtype)
    mu = d.mean(0)
    var = (d.var(0) if d.shape[0] > 1 else torch.zeros_like(mu)) / s ** 2 + floor
    return torch.log((((mu - y) / s) ** 2 / var).flatten(1).mean(-1) + 1e-6).cpu().numpy().astype(np.float32)


def load_affect3(ck, dev, key="affect"):
    """MU-3's affect from its life's checkpoint (cw_think_life5): NX3 inputs, its context and its committee."""
    aff = M4.Affect(nx=ck.get("affect_nx", NX3), nc=ck.get("affect_nc", 1), eff_kc=ck.get("affect_eff_kc", 0.0),
                    heads=ck.get(f"{key}_heads", 5)).to(dev)
    aff.load_state_dict(ck[key]); aff.fitted = ck.get("fitted", True)
    return aff


class Mind3(TK.Thinker):
    """MU-3 for E robots, with a body (its state given to act) and emotion (affect) that chooses the mental acts.

    fixed: always the habit (or fixed_acts); the comparison arm.
    lesion: None | "z_mean" (the feeling held at z_ref, its life's mean) | "z_shuffle" (the feelings permuted).
    explore (life): beliefs sampled while young (beta0), and each act an experiment with chance q_exp (q_exp_young at
    birth, fading with age), flagged in self.exp so only experiments teach emotion what an act does (OBS 5.137).
    safe: kappa; an act leaves the habit only where its heads agree it is better beyond their spread."""

    def __init__(self, wm, hand, memory, E, affect=None, device="cpu", fixed=False, fixed_acts=None, lesion=None,
                 z_ref=None, safe=2.0, explore=False, q_exp=0.1, q_exp_young=None, decide_every=10, seed=0, **kw):
        kw.setdefault("rng", np.random.default_rng(seed))
        super().__init__(wm, hand, memory, E, device=device, **kw)
        self.affect, self.fixed, self.lesion, self.z_ref, self.safe = affect, fixed, lesion, z_ref, safe
        self.explore, self.q_exp, self.q_exp_young, self.decide_every = explore, q_exp, q_exp_young, decide_every
        self.fixed_acts = list(M4.DEFAULT_ACTS if fixed_acts is None else fixed_acts)
        self.arng = np.random.default_rng(seed + 1)               # the acts' own chance, apart from thought's
        self.nz = affect.nf + affect.ns if affect is not None else 8
        self.z_sum = torch.zeros(self.nz, device=device); self.z_n = 0
        self.present = np.zeros(E, np.float32)                    # someone there to answer a call (set by the life)
        self.new_life()

    # ------------------------------------------------------------------ lives and episodes
    def new_life(self, idx=None):
        """A newborn feeling: for every robot, or for the reborn slots idx."""
        if idx is None:
            self.h, self.zs = self.affect.init_state(self.E, self.dev) if self.affect is not None else (None, None)
            self.zv = torch.zeros(self.E, self.nz, device=self.dev)
        elif len(idx):
            it = torch.as_tensor(np.asarray(idx), device=self.dev)
            if self.h is not None:
                self.h[it] = 0; self.zs[it] = 0
            self.zv[it] = 0

    def reset(self, ob):
        """A new episode: thought starts anew; the feeling carries on (new_life starts it)."""
        super().reset(ob)
        E = self.E
        self.t = 0; self.acts = np.tile(np.asarray(self.fixed_acts), (E, 1)); self.decided = np.zeros(E, bool)
        self.exp = np.zeros((E, len(M4.NOPT)), bool); self.call = np.zeros(E, bool)
        self.think_now = np.zeros(E, np.float32); self.e_now = np.ones(E, np.float32)
        self.age = np.full(E, float(M4.LIFE), np.float32)
        self.sur_b = np.zeros(E, np.float32); self.sur_w = np.zeros(E, np.float32)
        self.mem_om = np.zeros(E, np.float32); self.n_ev = np.zeros(E, int); self.jumps = np.zeros(E, int)
        self.x_last = np.zeros((E, NX3), np.float32)
        self.departed = np.zeros((E, len(M4.NOPT)), int); self.n_dec = 0   # how often each act left the habit

    # ------------------------------------------------------------------ the knobs (cw_think.Thinker's hooks)
    def _tier(self, w):
        k = int(self.acts[w, 0])
        return (self.n_recall, self.n_vary, self.H) if k == 1 else THINK3[k]      # the middle tier is the habit's

    def _manner(self, ws):
        k = self.acts[np.asarray(ws), 1]
        if (k == 1).all():
            return None, None, None                               # all neutral: the habit, exactly
        return SPEED[k], FIRM[k], RISK_W * np.asarray(M4.RISK)[k]

    def _plast(self, w):
        return PLAST3[int(self.acts[w, 2])]

    def _may_rethink(self, w):
        return int(self.acts[w, 3]) == 0

    # ------------------------------------------------------------------ feeling and choosing
    def z_used(self):
        """z as the acts see it, under a lesion."""
        z = self.zv
        if self.lesion == "z_mean" and self.z_ref is not None:
            return torch.as_tensor(self.z_ref, device=self.dev, dtype=z.dtype).expand_as(z)
        if self.lesion == "z_shuffle":
            return z[torch.as_tensor(self.arng.permutation(len(z)), device=self.dev)]
        return z

    def context(self):
        if self.affect is None or not getattr(self.affect, "nc", 0):
            return None
        return torch.as_tensor(self.present, device=self.dev, dtype=torch.float32)[:, None]

    def _decide(self):
        """The mental acts for the next period, from the feeling before them (as Mind4._decide)."""
        E = self.E; self.exp = np.zeros((E, len(M4.NOPT)), bool)
        if self.fixed or self.affect is None or not self.affect.fitted:
            new = np.tile(np.asarray(self.fixed_acts), (E, 1)); q = 0.2
        else:
            new = M4.choose_acts(self.affect, self.z_used(), self.age, self.arng, beta0=0.5 if self.explore else 0.0,
                                 eps0=0.0, eps1=0.0, c=self.context(), e=self.e_now, safe=self.safe); q = self.q_exp
            if self.q_exp_young is not None:                       # young: more of its acts are experiments
                young = np.exp(-np.asarray(self.age, np.float32) / (M4.LIFE / 2))[:, None]
                q = self.q_exp + (self.q_exp_young - self.q_exp) * young
        if self.explore and not self.fixed and self.affect is not None:
            r = self.arng.uniform(0, 1, new.shape) < q
            new[r] = (self.arng.integers(0, 1 << 30, new.shape) % np.asarray(M4.NOPT))[r]
            self.exp = r
        held = new[:, 3] == 1
        new[held, 5] = 0; self.exp[held, 5] = False                # a hold does not let go in the same breath
        self.acts = new
        self.departed += new != np.asarray(M4.DEFAULT_ACTS)[None]; self.n_dec += 1
        if self.plan is not None:                                  # let go: think again now, hotter
            for w in np.flatnonzero(new[:, 5] == 1):
                if not self.idle[w] and int(self.phase[w]) != TK.DONE:
                    self.phase[w] = TK.DONE; self.temperature[w] = min(1.0, self.temperature[w] + JUMP_HEAT)
                    self.jumps[w] += 1; self.events[w].append("jump")

    def act(self, ob, body=None, age=None):
        """ob: cw_objects.objects of the observation; body (E, 4): energy and wear (Body.state); age (E,) steps lived
        (None: grown). Returns fingertip targets (E, 9); self.call is this step's calls, self.think_now its thought
        (imagined member-steps / MU v4's THINK_REF, for the body)."""
        E = self.E
        self.age = np.full(E, float(M4.LIFE), np.float32) if age is None else np.asarray(age, np.float32)
        if body is not None:
            self.e_now = np.asarray(body, np.float32)[:, 0]
        self.decided = np.full(E, self.t % self.decide_every == 0)
        if self.decided[0]:
            self._decide()
        self.t += 1
        self.call = (self.acts[:, 4] == 1) & self.decided
        n0 = self.imagined.copy()
        out = super().act(ob)
        self.think_now = ((self.imagined - n0) / M4.THINK_REF).astype(np.float32)
        return out

    @torch.no_grad()
    def observe(self, ob, cmd, ob2, felt=None, sense=None, parent_msg=None):
        """After a step from ob to ob2 under fingertip targets cmd (E, 9): surprise, progress, memory, phase and events,
        then the feeling's next state. felt: Body.step's output; sense: the simulator's senses. Returns the affect
        input x (E, NX3)."""
        self.sur_b, self.sur_w = self._surprise(ob, cmd, ob2)
        x = self._affect_input(felt, sense, parent_msg, ob2)
        if self.affect is not None:
            self.h, self.zs, self.zv = self.affect.cell(self.T(x), self.h, self.zs)
            self.z_sum += self.zv.sum(0); self.z_n += self.E
        self.x_last = x
        return x

    def z_mean(self):
        """The average feeling so far (for the z_mean lesion)."""
        return (self.z_sum / max(self.z_n, 1)).cpu().numpy()

    def _surprise(self, ob, cmd, ob2):
        E, T = self.E, self.T
        zero = np.zeros(E, np.float32); sb = sw = zero
        m, f, t = T(ob["movable"]), T(ob["fixed"]), T(ob["tips"])
        c = T(cmd).reshape(E, 9) - t.reshape(E, 9)                 # the command as the models know it (as imagined)
        if self.hand is not None:
            sb = surprise(self.hand(m, f, t, c), T(ob2["tips"]) - t, self.hand.scale)
        if self.wm is not None and m.shape[1]:
            sw = surprise(self.wm(m, f, t, c)[..., 0:6], OW.delta_objects(m, T(ob2["movable"]))[..., 0:6],
                          self.wm.scale[0:6])
        return sb, sw

    def _felt(self, ob2):
        """Progress against imagination, memory's signals (E, 4), the phase (E, 7) and this step's events (E, 4)."""
        E = self.E
        progress = np.zeros(E, np.float32); mem = np.zeros((E, 4), np.float32)
        phase = np.zeros((E, len(TK.PHASES)), np.float32); ev = np.zeros((E, len(EVENTS)), np.float32)
        self.mem_om *= 0.9
        if self.plan is None:
            phase[:, TK.APPROACH] = 1
            return progress, mem, phase, ev
        blk = self.plan.block.cpu().numpy(); goal = self.plan.goal.cpu().numpy(); ph = self.phase.cpu().numpy()
        depth = self.plan.depth.cpu().numpy()
        for w in range(E):
            new = self.events[w][self.n_ev[w]:]; self.n_ev[w] = len(self.events[w])
            for j, k in enumerate(EVENTS):
                ev[w, j] = float(k in new)
            if "slip" in new or "drop" in new:                     # a felt write, as strong as plast made it
                self.mem_om[w] = max(self.mem_om[w], self._plast(w) * (1.0 if "drop" in new else 0.5) / PLAST3[-1])
            phase[w, TK.DONE if self.idle[w] else int(ph[w])] = 1
            if self.idle[w]:
                continue
            key = (w, int(blk[w]))
            progress[w] = np.linalg.norm(ob2["movable"][w, blk[w], 3:6] - goal[w]) - self.expect[w]
            bad = sum(self.gut.get(key, {}).values())
            mem[w] = (bad / (1.0 + bad), self.felt_depth.get(key, float(depth[w])) * 100, self.mem_om[w],
                      float(key in self.felt_depth or key in self.gut))
        return progress, mem, phase, ev

    def _affect_input(self, felt, sense, parent_msg, ob2):
        E = self.E; x = np.zeros((E, NX3), np.float32); o = 0
        progress, mem, phase, ev = self._felt(ob2)
        if felt is not None:
            x[:, o] = felt["e"]; x[:, o + 1:o + 4] = felt["w"]
        o += 4
        if sense is not None:
            x[:, o:o + 3] = sense["tip_force"] / 2.0; x[:, o + 3:o + 6] = sense["tip_force_cube"] / 2.0
        o += 6
        if felt is not None:
            x[:, o] = felt["de"] * 100
        o += 1
        x[:, o], x[:, o + 1] = self.sur_b, self.sur_w; o += 2
        x[:, o] = np.clip(progress * 10, -5, 5); o += 1
        assert o == M4.X_UNSETTLED
        x[:, o] = np.clip(self.unc * 10, 0, 5); o += 1                           # the plan's unsureness
        x[:, o:o + 4] = mem; o += 4
        x[:, o:o + M4.NM] = M4.acts_onehot(self.acts); o += M4.NM
        assert o == X_EXTRA
        x[:, o:o + len(TK.PHASES)] = phase; o += len(TK.PHASES)                  # where it is in its action
        x[:, o:o + len(EVENTS)] = ev; o += len(EVENTS)                           # what it just felt
        x[:, o] = 0 if parent_msg is None else parent_msg; o += 1
        x[:, o] = self.present; o += 1                                           # someone is there (OBS 5.124)
        x[:, o] = self.age / M4.LIFE; o += 1                                     # (age stays last)
        assert o == NX3
        return x
