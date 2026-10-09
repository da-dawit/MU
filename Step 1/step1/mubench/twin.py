"""A physics-free TWIN of MU-Bench grasp (OBS 5.65): the same objects and the same felt signature, decided by the rules the
MuJoCo calibration showed instead of simulated. It runs ~1,000x faster, so the agents' LOGIC can be diagnosed on a laptop
in seconds (the owner's rule: no experiments on the Mac). It is a development tool; every claim is made in MuJoCo.

Rules (from the MuJoCo physics v1 calibration, OBS 5.50; the same thresholds the Oracle uses):
  need = 1.15 m g / (2 mu)             the grip that holds it through the lift (measured in MuJoCo: 1.1-1.2)
  held  if F >= need (lifted 1.0), else slipped (lifted 0.0)
  broke if the squeeze peak exceeds the break force; the peak is F x 1.0-1.1 (glass ~1.1), as measured
  the gentle heft at 3 N: airborne if 3 >= need; felt weight heft = m g / 10 when it lifts; a heft can crush (peak 3 x
  1.05..1.6 for the lightest cans, as seen in MuJoCo, where the squeeze transient crushed empty cans)
  pain = heat x contact time (~1.5 s per attempt)
  load (the peak pull on the arm during the lift, as MuJoCo measures it; OBS 5.80) = (the hand's own lift transient
       + min(m g, 2 F mu)) / 10: a grip that cannot lift the object transmits only what its friction can hold, so a heavy
       thing cannot be weighed by a gentle heft. Transient: 12.1 N for the gentle heft, 36.1 N + m g / 10 for a real
       lift (measured in MuJoCo, 2026-10-09). Until OBS 5.80 the twin reported m g / 10 for every load, which let a 2.3 kg
       kettlebell feel heavier than a brick in the gentle heft, as it never does in MuJoCo.
"""
from __future__ import annotations

import numpy as np


class TwinEnv:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.obj = None

    def reset(self, obj):
        self.obj = obj
        return obj.appearance()

    def _need(self):
        o = self.obj
        return 1.15 * o.mass * 9.81 / (2 * o.friction)            # MuJoCo holds at ~1.1-1.2 x m g / 2 mu (OBS 5.65)

    def attempt(self, force: float, speed: float = 0.3, lift: float = 0.15):
        o = self.obj
        heft = lift < 0.1
        peak = force * (self.rng.uniform(1.05, 1.6) if o.mass < 0.03 else self.rng.uniform(1.0, 1.15))   # light things: squeeze transient
        felt = dict(lifted=0.0, broke=0.0, slip=0.0, peak=peak / 100, pain=o.hot * 1.5, effort=force * 1.5 / 100,
                    heft=0.0, load=0.0, airborne=0.0)
        if peak > o.break_force:
            felt["broke"] = 1.0
            return felt
        lifts = force >= self._need()
        if lifts:
            felt["lifted"] = 1.0; felt["airborne"] = 1.0; felt["heft"] = o.mass * 9.81 / 10
        else:
            felt["slip"] = 1.0
        w = o.mass * 9.81
        transient = 12.1 if heft else 36.1 + (w / 10 if lifts else 0.0)
        felt["load"] = (transient + (w if lifts else min(w, 2 * force * o.friction))) / 10
        return felt

    def probe(self, force: float = 3.0, speed: float = 0.1, lift: float = 0.03):
        return self.attempt(force, speed, lift)

    def oracle_force(self):
        from .mu2 import FORCES
        o = self.obj; need = self._need()
        ok = FORCES[(FORCES >= need) & (FORCES * 1.2 < o.break_force)]
        return float(ok[0]) if len(ok) else float(FORCES[np.argmin(np.abs(FORCES - need))])

    def breaks_at(self, F: float) -> bool:
        return F * 1.2 >= self.obj.break_force
