"""Tests for the MU-Bench suite task PUSH (seconds): contract, oracle success in simulation, monotone window, probe
informativeness for the look-alikes, and the changed world.   PYTHONPATH=. python scripts/test_task_push.py"""
import time
import numpy as np
from step1.mubench.tasks import get_task
from step1.mubench.tasks.push import need_level
from step1.mubench.env import sample_object
from step1.mubench.mu2 import outcome, FORCES

t0 = time.time(); T = get_task("push"); E = T.env(0); rng = np.random.default_rng(1)
KEYS = {"lifted", "broke", "slip", "peak", "pain", "effort", "heft", "load", "airborne"}
o = sample_object(T.families[0], rng); app = E.reset(o); f = E.attempt(7.0)
assert set(f) == KEYS and all(isinstance(v, float) for v in f.values()), f
assert np.allclose(app, o.appearance())
ok = n = 0; rows = []; dt = []
for fam in T.families + T.novel:
    succ = []; air = []; hf = []; brk = []
    for _ in range(10):
        o = sample_object(fam, rng); E.reset(o); F = E.oracle_force()
        a = time.time(); f = E.attempt(F); dt.append(time.time() - a)
        succ.append(outcome(f) == "held"); brk.append(o.break_force)
        E.reset(o); p = E.probe(); air.append(p["airborne"]); hf.append(p["heft"])
        # monotone window in OUTCOMES (what MU-2 and the oracle assume): short ... short, landed ... landed, fell ... fell
        seq = "".join({"slip": "s", "held": "h", "broke": "b"}[outcome(E.attempt(L))] for L in FORCES)
        assert seq == "s" * seq.count("s") + "h" * seq.count("h") + "b" * seq.count("b"), (fam.name, seq)
    n += 10; ok += sum(succ)
    rows.append(f"{fam.name:14s} need {np.mean([need_level(sample_object(fam, rng).friction) for _ in range(5)]):5.1f} "
                f"fall {np.mean(brk):5.1f}  probe airborne {np.mean(air):.2f} heft {np.mean(hf):.2f}  oracle {sum(succ)}/10")
print("\n".join(rows))
assert ok / n >= 0.98, f"oracle success {ok}/{n}"
# the look-alike pair differ in what the probe shows
d = {f.name: f for f in T.families}
pa = []
for name in T.lookalike:
    o = sample_object(d[name], rng); E.reset(o); p = E.probe(); pa.append((p["airborne"], p["heft"]))
assert pa[0] != pa[1] and (pa[0][0] != pa[1][0] or abs(pa[0][1] - pa[1][1]) > 0.5), pa
# the changed world lowers the needed level (pushing as before now overshoots)
for name in ("steel_puck", "wood_puck"):
    o = sample_object(d[name], rng); before = need_level(o.friction); o = T.change(o)
    assert o.family.endswith("_wet") and need_level(o.friction) < 0.75 * before, (name, before, need_level(o.friction))
print(f"oracle success {ok}/{n}; time per attempt {np.mean(dt) * 1000:.1f} ms; all push tests passed in {time.time() - t0:.1f} s")
