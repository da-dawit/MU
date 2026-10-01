"""MU-2 v0 on MU-Bench (ADR-E48/E49, math/16): one-shot felt memory + analogy by felt similarity + doubt + knowing what it
does not know (value of information), choosing a grip for objects whose physics vision cannot see. No reward function, no
policy network, no gradient: every attempt is remembered with what it felt like, and the next choice is made from that.

Memory: one record per attempt — the object's appearance, what the object FELT like (felt weight; whether it held under a
gentle squeeze, once known), the grip force, and the outcome (held / slipped / broke).
Physics sense (innate, like a child's): breaking at force F means breaking at any larger force; holding at F means holding
at any larger force (until it breaks); slipping at F means slipping at any smaller force.
Analogy: experience transfers between objects by similarity — appearance, and FELT similarity once the object has been
felt. Look-alikes that act differently separate as soon as they are felt (M7).
Doubt: beliefs are Beta distributions; MU acts on a plausible draw (posterior sampling).
Knowing what it does not know: a gentle heft (5 N, lift 3 cm, then held still) is chosen when its expected value of information — how much
better the grip choice would be after feeling the object — exceeds its cost. Nothing tells MU to heft.
Value: a held object relieves the task (1); a slip leaves a retry (worth V_CONT); a break ends the chance (0); force costs
a little effort. Breaking is worse than slipping only because it ends the chance — no designed penalty.
"""
from __future__ import annotations

import numpy as np

FORCES = np.array([3.0, 5.0, 7.0, 10.0, 14.0, 20.0, 30.0])
PROBE = dict(force=5.0, speed=0.1, lift=0.03)        # a still heft: firm enough to hold light things, gentle
SUCCESS_LIFT = 0.7
V_CONT, EFFORT, PROBE_COST = 0.5, 0.004, 0.05


def outcome(felt: dict) -> str:
    if felt["broke"]:
        return "broke"
    return "held" if felt["lifted"] >= SUCCESS_LIFT else "slip"


class MU2:
    """felt=False, probe=False gives the visual-analogy baseline (MAGIC / Robo-ABC / DINOBot style: transfer by looks)."""

    def __init__(self, felt: bool = True, probe: bool = True, thompson: bool = True, sigma_app: float = 0.12,
                 sigma_heft: float = 0.15, same_obj: float = 6.0, seed: int = 0):
        self.felt_sim, self.can_probe, self.thompson = felt, probe, thompson
        self.sa, self.sh, self.same = sigma_app, sigma_heft, same_obj
        self.rng = np.random.default_rng(seed)
        self.R = []                     # records: dict(obj, app, F, out, probe)
        self.felt_of = {}               # obj -> dict(load=float|None, gentle=0/1|None): the heft — held? and its still weight
        self.obj = -1

    # ------------------------------------------------------------------ an object arrives
    def start_object(self, app: np.ndarray):
        self.obj += 1; self.app = np.asarray(app, float); self.felt_of[self.obj] = dict(load=None, gentle=None)
        self.probed = False

    def _sim(self, r, felt_now=None):
        if r["obj"] == self.obj:
            return self.same
        w = np.exp(-np.sum((self.app - r["app"]) ** 2) / (2 * self.sa ** 2))
        if self.felt_sim:
            fa = self.felt_of[self.obj] if felt_now is None else felt_now
            fb = self.felt_of[r["obj"]]
            if fa["gentle"] is not None and fb["gentle"] is not None:
                w *= 1.0 if fa["gentle"] == fb["gentle"] else 0.05
                w *= np.exp(-(fa["load"] - fb["load"]) ** 2 / (2 * self.sh ** 2))
        return w

    def _betas(self, felt_now=None, like=None):
        """(7,) Beta parameters for break and hold at each force, from all similar experience (monotone physics sense).
        like=o: as if the current object were past object o (only o's and the current object's experience counts)."""
        ab, bb = np.full(len(FORCES), 0.5), np.full(len(FORCES), 0.5)
        ah, bh = np.full(len(FORCES), 0.5), np.full(len(FORCES), 0.5)
        for r in self.R:
            if like is not None:
                w = self.same if r["obj"] in (like, self.obj) else 0.0
            else:
                w = self._sim(r, felt_now)
            if w < 1e-4:
                continue
            F = r["F"]
            if r["out"] == "broke":
                ab += w * (FORCES >= F)                       # broke at F -> breaks at any larger force
            else:
                bb += w * (FORCES <= F)                       # did not break at F -> safe at any smaller force
                if not r["probe"]:
                    if r["out"] == "held":
                        ah += w * (FORCES >= F)               # held at F -> holds at any larger force
                    else:
                        bh += w * (FORCES <= F)               # slipped at F -> slips at any smaller force
                elif r["out"] == "slip":
                    bh += w * (FORCES <= F)                   # slipped even at the gentle heft
        return ab, bb, ah, bh

    @staticmethod
    def _value(p_break, p_hold):
        p_succ = (1 - p_break) * p_hold
        p_slip = (1 - p_break) * (1 - p_hold)
        return p_succ + V_CONT * p_slip - EFFORT * FORCES

    def _best_mean_value(self, felt_now=None, like=None):
        ab, bb, ah, bh = self._betas(felt_now, like)
        return float(np.max(self._value(ab / (ab + bb), ah / (ah + bh))))

    def _voi(self):
        """Value of feeling the object first = the expected value of knowing WHICH past object this one is really like.
        MU imagines the object to be each similar-looking past object in turn and asks how much better it could choose
        then. When looks agree with experience (every egg needed a gentle grip) this is ~0; when they contradict it (some
        of these jars needed 5 N, others 20 N) feeling first is worth it. Under total ignorance — nothing like this was
        ever met — information is worth most: feel first."""
        now = self._best_mean_value()
        objs = sorted({r["obj"] for r in self.R if r["obj"] != self.obj and not r["probe"]})
        ws, vals = [], []
        for o in objs:
            w = np.exp(-np.sum((self.app - self._app_of[o]) ** 2) / (2 * self.sa ** 2))
            if w > 0.05:
                ws.append(w); vals.append(self._best_mean_value(like=o))
        if not ws:
            return np.inf
        ws = np.array(ws) / np.sum(ws)
        # a heft can itself break what is fragile: the information is only worth it if the object survives the heft
        ab, bb, _, _ = self._betas()
        pb = float(ab[1] / (ab[1] + bb[1]))                  # P(break) at the heft force (5 N) from experience
        return (1 - pb) * float(np.dot(ws, vals)) - now

    # ------------------------------------------------------------------ choose and learn
    def choose(self):
        """('probe', None) or ('grasp', F)."""
        if not hasattr(self, "_app_of"):
            self._app_of = {}
        self._app_of[self.obj] = self.app
        if self.can_probe and not self.probed and self.felt_of[self.obj]["gentle"] is None:
            if self._voi() > PROBE_COST:
                return "probe", None
        ab, bb, ah, bh = self._betas()
        if self.thompson:
            pb, ph = self.rng.beta(ab, bb), self.rng.beta(ah, bh)
        else:
            pb, ph = ab / (ab + bb), ah / (ah + bh)
        return "grasp", float(FORCES[int(np.argmax(self._value(pb, ph)))])

    def observe(self, kind: str, F, felt: dict):
        out = outcome(felt) if kind == "grasp" else ("broke" if felt["broke"] else ("held" if felt["lifted"] >= 0.5 else "slip"))
        Fv = PROBE["force"] if kind == "probe" else F
        self.R.append(dict(obj=self.obj, app=self.app, F=Fv, out=out, probe=(kind == "probe")))
        f = self.felt_of[self.obj]
        if kind == "probe":
            self.probed = True
            f["gentle"] = 1 if out == "held" else 0
            f["load"] = float(felt["heft"])                    # the still weight felt by the arm (0 if it slipped out)
        return out


class Oracle:
    """Knows the hidden physics: picks the gentlest force that holds without breaking (the ceiling)."""

    def __init__(self, env):
        self.env = env

    def start_object(self, app):
        o = self.env.obj
        need = 1.6 * o.mass * 9.81 / (2 * o.friction)                 # holding force, with the dynamic margin measured
        ok = FORCES[(FORCES >= need) & (FORCES * 1.2 < o.break_force)]
        self.F = float(ok[0]) if len(ok) else float(FORCES[np.argmin(np.abs(FORCES - need))])

    def choose(self):
        return "grasp", self.F

    def observe(self, kind, F, felt):
        return outcome(felt)


class Fixed:
    def __init__(self, F):
        self.F = F

    def start_object(self, app):
        pass

    def choose(self):
        return "grasp", self.F

    def observe(self, kind, F, felt):
        return outcome(felt)
