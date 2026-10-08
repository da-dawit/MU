"""The MU-Bench SUITE (OBS 5.65): many manipulation tasks, one interface, so that MU-2 and every baseline run unchanged on
each (the TD3/DDPG practice of testing on many tasks, with MU's own subject: hidden physical properties).

A task = known families (looks visible, physics hidden), look-alike families with OPPOSITE needs, never-seen families
(test only), a changed world (same looks, different physics), and an environment.

THE ENVIRONMENT CONTRACT (every task's Env(seed) implements it; `step1/mubench/env.py:MUBenchEnv` is the grasp task):
  reset(obj: ObjectSpec) -> np.ndarray(8)          places the object; returns obj.appearance() only
  attempt(force, speed=0.3, lift=0.15) -> felt     one real attempt at ACTION LEVEL `force` in [3, 30] (the agents' scale:
                                                   FORCES = 3, 5, 7, 10, 14, 20, 30; TD3 acts continuously on 3..30)
  probe(force=3.0, speed=0.1, lift=0.03) -> felt   the gentle test version of the action at the gentlest level; it does not
                                                   finish the object
  oracle_force() -> float                          the gentlest level in FORCES that succeeds without breaking the current
                                                   object (break threshold with a x1.2 margin)
  breaks_at(F) -> bool                             would a real attempt at level F break the current object
  obj                                              the current ObjectSpec (obj.break_force is in LEVEL units)
felt (dict of floats): lifted (success fraction; >= 0.7 is success), broke (1 = irreversible: the object is lost),
  slip (1 - lifted when not broken), peak, pain, effort, heft (continuous felt reading of the hidden property),
  load, airborne (probe only: 1 if the gentlest level already suffices; MU records `heft` as the felt property then).
  heft_bound (optional, OBS 5.78; twist and drawer): 1 if the object held fast, so `heft` is only a lower bound ("at least
  this tight"); the robot knows its pull moved nothing. Tasks whose reading is always a value omit it.
MU-2, the oracle and the ladder assume MONOTONE WINDOW physics: success needs level >= need(obj); level >= break(obj)
  destroys it. need and break differ by family; some families look alike and need opposite things.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class Task:
    name: str
    families: list                  # known families (development and the online stream)
    lookalike: tuple                # names of the look-alike families
    novel: list                     # never-seen families (test only)
    env: Callable                   # Env class: env(seed)
    change: Callable                # change(obj) -> obj: the changed world (same looks); returns the object (modified or not)
    about: str = ""
    change_all: Callable = None     # (OBS 5.78) a world that changes MANY kinds at once (a cold room); None if not built


def _grasp_change(o):
    if o.family in ("brick", "jar_full"):
        o.friction *= 0.55; o.family = o.family + "_wet"              # same look, about twice the grip needed
    return o


def get_task(name: str, bench: str = "v2") -> Task:
    """The task registry. 'grasp' is MU-Bench (v1 or v2 families); the other tasks live in their own modules."""
    if name == "grasp":
        from ..env import MUBenchEnv, FAMILIES, NOVEL, FAMILIES_V2, NOVEL_V2, LOOKALIKE_V2
        fam, nov, look = (FAMILIES_V2, NOVEL_V2, LOOKALIKE_V2) if bench == "v2" else (FAMILIES, NOVEL, ("jar_full", "jar_glass"))
        return Task("grasp", fam, look, nov, MUBenchEnv, _grasp_change,
                    "grasp and lift: hidden mass, friction, fragility, heat; crush = irreversible")
    import importlib
    mod = importlib.import_module(f".{name}", __name__)
    return mod.TASK


TASK_NAMES = ("grasp", "push", "twist", "press", "drawer")
