"""Test of the MU-Bench suite task DRAWER (step1/mubench/tasks/drawer.py), tiny (a few seconds; laptop-safe):
the environment contract, the oracle (simulated, not analytic), monotone window physics, the look-alike pair under the
probe, the changed world, the probe's safety, visual distinctness, and a calibration table per family.

  cd "Step 1" && PYTHONPATH=. python scripts/test_task_drawer.py
"""
from __future__ import annotations

import copy, signal, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from step1.mubench.tasks import Task, get_task                                   # noqa: E402
from step1.mubench.tasks.drawer import TASK, DrawerEnv, SWOLLEN, MARGIN, OPEN     # noqa: E402
from step1.mubench.env import sample_object                                      # noqa: E402
from step1.mubench.mu2 import FORCES, outcome                                    # noqa: E402

FELT_KEYS = {"lifted", "broke", "slip", "peak", "pain", "effort", "heft", "load", "airborne", "heft_bound"}   # OBS 5.78
N_ORACLE, N_CAL = 100, 20


def test_contract(env, rng):
    t = get_task("drawer")
    assert t is TASK and isinstance(t, Task) and t.name == "drawer" and t.env is DrawerEnv and t.about
    names = [f.name for f in t.families]
    assert len(names) == 7 and len(set(names)) == 7, names
    assert len(t.lookalike) == 2 and set(t.lookalike) <= set(names)
    assert 2 <= len(t.novel) <= 3 and not {f.name for f in t.novel} & set(names)
    a, b = [f for f in t.families if f.name in t.lookalike]
    assert (a.shape, a.rgb, a.size) == (b.shape, b.rgb, b.size), "look-alikes must look identical"
    for f in t.families + t.novel:                                       # the probe (level 3) never snaps a handle
        assert f.break_force[0] >= 4.5, f.name
    o = sample_object(t.families[0], rng)
    app = env.reset(o)
    assert isinstance(app, np.ndarray) and app.shape == (8,) and np.allclose(app, o.appearance()) and env.obj is o
    calls = [lambda: env.attempt(5.0), lambda: env.attempt(7.0, 0.3), lambda: env.attempt(force=3.0, speed=0.1, lift=0.03),
             lambda: env.probe(), lambda: env.probe(force=3.0, speed=0.1, lift=0.03)]
    for i, call in enumerate(calls):
        env.reset(o)
        felt = call()
        assert set(felt) == FELT_KEYS, sorted(felt)
        assert all(type(v) is float for v in felt.values()), felt
        assert felt["pain"] == 0.0 and felt["load"] == felt["heft"] and felt["heft"] > 0 and felt["effort"] > 0
        assert 0.0 <= felt["lifted"] <= 1.0 and felt["broke"] in (0.0, 1.0) and felt["airborne"] in (0.0, 1.0)
        if not felt["broke"]:
            assert abs(felt["slip"] - (1.0 - felt["lifted"])) < 1e-12
        if i >= 3:                                                       # the probe pushes the drawer back closed
            assert env.data.qpos[env.qadr] == 0.0
    assert env.attempt(7.0)["peak"] == 0.07
    F = env.oracle_force()
    assert isinstance(F, float) and F in FORCES
    assert env.breaks_at(30.0) == bool(30.0 * MARGIN >= o.break_force)
    # irreversible: a snapped handle stays snapped until a new reset
    j = next(f for f in t.families if f.name == "jewelry_box")
    env.reset(sample_object(j, rng))
    f1, f2 = env.attempt(10.0), env.attempt(3.0)
    assert f1["broke"] == 1.0 and f1["lifted"] == 0.0 and f2["broke"] == 1.0, (f1, f2)
    print("contract: OK (felt keys, floats, appearance, probe closes the drawer, snap is irreversible)")


def test_oracle_and_monotone(env, rng):
    fams = TASK.families + TASK.novel
    objs = [sample_object(fams[i % len(fams)], rng) for i in range(N_ORACLE)]
    succ, n_att, t_att, t_max = [], 0, 0.0, 0.0
    S = np.full((len(objs), len(FORCES)), np.nan)                        # opened (1/0) per object and level; nan: snapped
    for i, o in enumerate(objs):
        env.reset(o)
        L = env.oracle_force()
        assert not env.breaks_at(L), (o.family, L)
        env.reset(o)
        succ.append(outcome(env.attempt(L, 0.3)) == "held")
        prev = False
        for j, F in enumerate(FORCES):                                   # every level, from the drawer shut
            t0 = time.perf_counter()
            env.reset(o)
            felt = env.attempt(float(F), 0.3)
            dt = time.perf_counter() - t0
            n_att += 1; t_att += dt; t_max = max(t_max, dt)
            out = outcome(felt)
            assert (out == "broke") == bool(F >= o.break_force), (o.family, F, o.break_force, out)
            if F < o.break_force:
                ok = out == "held"
                assert ok or not prev, f"{o.family}: opened at a lower level but not at {F}"
                prev = prev or ok
                S[i, j] = float(ok)
            if out == "held":                                            # heft = the stuck-ness, the same at any level
                assert abs(felt["heft"] * 10 - o.friction) < 0.02, (o.family, felt["heft"], o.friction)
    p = float(np.mean(succ))
    print(f"oracle: {100 * p:.1f}% success over {len(objs)} objects ({len(fams)} families incl. look-alikes and never-seen)")
    assert p >= 0.98
    pairs = []                                                           # the same objects, both levels below their break
    for j in range(len(FORCES) - 1):
        both = ~np.isnan(S[:, j + 1])
        lo, hi = S[both, j].mean(), S[both, j + 1].mean()
        pairs.append(f"{int(FORCES[j])}->{int(FORCES[j + 1])}: {100 * lo:.0f}->{100 * hi:.0f}% (n={both.sum()})")
        assert hi >= lo, pairs[-1]
    print("monotone (per object, and per level pair on the same objects below their break level):\n  " +
          "  ".join(pairs))
    return t_att / n_att, t_max


def test_lookalike(env, rng):
    out = {}
    for name in TASK.lookalike:
        fam = next(f for f in TASK.families if f.name == name)
        air, heft = [], []
        for _ in range(N_CAL):
            env.reset(sample_object(fam, rng))
            felt = env.probe()
            air.append(felt["airborne"]); heft.append(felt["heft"])
        out[name] = (np.mean(air), np.min(heft), np.max(heft))
    (s_air, s_lo, s_hi), (m_air, m_lo, m_hi) = out[TASK.lookalike[0]], out[TASK.lookalike[1]]
    print(f"look-alikes under the probe: {TASK.lookalike[0]} airborne {s_air:.2f} heft {s_lo:.3f}-{s_hi:.3f} | "
          f"{TASK.lookalike[1]} airborne {m_air:.2f} heft {m_lo:.3f}-{m_hi:.3f}")
    assert abs(s_air - m_air) >= 0.9 or s_hi < m_lo or m_hi < s_lo


def test_change(env, rng):
    for f in TASK.families:
        o = sample_object(f, rng); before = (o.family, o.friction)
        o2 = TASK.change(copy.deepcopy(o))
        if f.name not in SWOLLEN:
            assert (o2.family, o2.friction) == before, f.name
            continue
        ratios = []
        for _ in range(10):
            o = sample_object(f, rng)
            env.reset(o); n0 = env.need_level()
            o2 = TASK.change(copy.deepcopy(o))
            assert o2.family == f.name + "_swollen" and o2.appearance().tolist() == o.appearance().tolist()
            env.reset(o2); n1 = env.need_level()
            assert n1 > n0, (f.name, n0, n1)
            ratios.append(n1 / n0)
        print(f"changed world: {f.name}_swollen needs x{np.mean(ratios):.2f} (x{np.min(ratios):.2f}-{np.max(ratios):.2f})")
        assert 1.6 <= np.min(ratios) and np.max(ratios) <= 2.6


def test_distinct():
    fams = TASK.families + TASK.novel
    app = {f.name: np.concatenate([[1.0 - f.shape, float(f.shape)], f.rgb, np.array(f.size) * 10.0]) for f in fams}
    d = min((np.linalg.norm(app[a.name] - app[b.name]), a.name, b.name) for i, a in enumerate(fams) for b in fams[i + 1:]
            if {a.name, b.name} != set(TASK.lookalike))
    print(f"looks: the closest two different-looking families are {d[1]} and {d[2]} (distance {d[0]:.2f})")
    assert d[0] > 0.3


def calibration_table(env, rng):
    rows = [(f, "known") for f in TASK.families] + [(f, "never-seen") for f in TASK.novel] + \
           [(f, "changed") for f in TASK.families if f.name in SWOLLEN]
    print(f"\n{'family':<24}{'kind':<11}{'need level':>19}  {'oracle levels':<16}{'break level':>13}"
          f"{'probe air':>10}{'heft mean':>10}{'oracle ok':>10}")
    for f, kind in rows:
        need, brk, air, heft, ok, lev = [], [], [], [], [], {}
        for _ in range(N_CAL):
            o = sample_object(f, rng)
            if kind == "changed":
                o = TASK.change(o)
            env.reset(o)
            need.append(env.need_level(0.02))
            felt = env.probe()
            assert felt["broke"] == 0.0, (o.family, "the probe snapped a handle")
            air.append(felt["airborne"]); heft.append(felt["heft"])
            L = env.oracle_force(); lev[int(L)] = lev.get(int(L), 0) + 1
            env.reset(o)
            ok.append(outcome(env.attempt(L)) == "held")
            brk.append(o.break_force)
        name = f.name + ("_swollen" if kind == "changed" else "")
        b = "inf" if not np.isfinite(brk[0]) else f"{min(brk):.1f}-{max(brk):.1f}"
        levs = " ".join(f"{k}:{v}" for k, v in sorted(lev.items()))
        print(f"{name:<24}{kind:<11}{np.mean(need):>7.2f} [{min(need):5.2f}-{max(need):5.2f}]  {levs:<16}{b:>13}"
              f"{np.mean(air):>10.2f}{np.mean(heft):>10.3f}{100 * np.mean(ok):>9.0f}%")
        assert np.mean(ok) == 1.0, name


def main():
    signal.alarm(14)                                                     # laptop rule: never longer than 15 s
    t0 = time.time()
    rng = np.random.default_rng(0)
    env = DrawerEnv(0)
    test_contract(env, rng)
    ms, ms_max = test_oracle_and_monotone(env, rng)
    test_lookalike(env, rng)
    test_change(env, rng)
    test_distinct()
    calibration_table(env, rng)
    print(f"\ntime per attempt (reset + pull, <= {OPEN * 100:.0f} cm in <= 0.4 s simulated): {1e3 * ms:.2f} ms mean, "
          f"{1e3 * ms_max:.2f} ms max")
    assert ms < 0.05
    print(f"all drawer tests passed in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
