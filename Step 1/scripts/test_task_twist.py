"""Tests for the MU-Bench suite task TWIST (seconds): contract, oracle success in simulation, monotone window, probe
informativeness for the look-alikes, and the changed world.   PYTHONPATH=. python scripts/test_task_twist.py"""
import time
import numpy as np
from step1.mubench.tasks import get_task
from step1.mubench.tasks.twist import STICKY as COLD
from step1.mubench.env import sample_object
from step1.mubench.mu2 import outcome, FORCES

t0 = time.time(); T = get_task("twist"); E = T.env(0); rng = np.random.default_rng(1)
KEYS = {"lifted", "broke", "slip", "peak", "pain", "effort", "heft", "load", "airborne", "heft_bound"}   # bound: OBS 5.78
o = sample_object(T.families[0], rng); app = E.reset(o); f = E.attempt(7.0)
assert set(f) == KEYS and all(isinstance(v, float) for v in f.values()), f
assert np.allclose(app, o.appearance())
ok = n = 0; rows = []; dt = []
for fam in T.families + T.novel:
    succ = []; air = []; hf = []; brk = []; need = []
    for _ in range(10):
        o = sample_object(fam, rng); E.reset(o); F = E.oracle_force()
        E.reset(o); a = time.time(); f = E.attempt(F); dt.append(time.time() - a)
        succ.append(outcome(f) == "held"); brk.append(o.break_force)
        E.reset(o); need.append(E.need_level())
        E.reset(o); p = E.probe(); air.append(p["airborne"]); hf.append(p["heft"])
        assert not p["broke"], (fam.name, "the probe broke it")
        seq = ""
        for L in FORCES:                                                    # monotone window in outcomes
            E.reset(o); seq += {"slip": "s", "held": "h", "broke": "b"}[outcome(E.attempt(L))]
        assert seq == "s" * seq.count("s") + "h" * seq.count("h") + "b" * seq.count("b"), (fam.name, seq)
        for L in FORCES:                                                    # it breaks exactly at its break level
            E.reset(o); assert bool(E.attempt(L)["broke"]) == (L >= o.break_force), (fam.name, L, o.break_force)
    n += 10; ok += sum(succ)
    rows.append(f"{fam.name:18s} need {np.mean(need):5.1f} break {np.mean(brk):6.1f}  probe airborne {np.mean(air):.2f} "
                f"heft {np.mean(hf):.2f}  oracle {sum(succ)}/10")
print("\n".join(rows))
assert ok / n >= 0.98, f"oracle success {ok}/{n}"
d = {f.name: f for f in T.families}
pa = []
for name in T.lookalike:
    o = sample_object(d[name], rng); E.reset(o); p = E.probe(); pa.append((p["airborne"], round(p["heft"], 3)))
assert pa[0][0] != pa[1][0], pa
for name in COLD:                                                          # the changed world raises the need
    o = sample_object(d[name], rng); E.reset(o); before = E.need_level(); o = T.change(o); E.reset(o); after = E.need_level()
    assert o.family.endswith("_sticky") and after > 1.6 * before, (name, before, after)
print(f"oracle success {ok}/{n}; time per attempt {np.mean(dt) * 1000:.1f} ms; all twist tests passed in {time.time() - t0:.1f} s")
