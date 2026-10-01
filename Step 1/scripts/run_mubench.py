"""MU-Bench v0 protocol (math/16 §4–5). A life: a development stream of objects from the known families, then three test
streams with nothing reset — new instances of known families, look-alike jars with opposite needs (M7), and families never
met (analogy by essence). Up to K attempts per object; an object ends when held (success), broken, or out of attempts.

  python scripts/run_mubench.py --agents mu2 visual oracle fixed10 --seeds 0 1 2 3 --dev 60 --test 30 --out results/mubench
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from step1.mubench.env import MUBenchEnv, FAMILIES, NOVEL, sample_object          # noqa: E402
from step1.mubench.mu2 import MU2, Oracle, Fixed, PROBE                           # noqa: E402
from step1.mubench.baselines import PGBandit, RL2                                 # noqa: E402


def make(name, env, seed):
    if name == "mu2":
        return MU2(seed=seed)
    if name == "mu2_noprobe":
        return MU2(probe=False, seed=seed)
    if name == "visual":
        return MU2(felt=False, probe=False, seed=seed)
    if name == "oracle":
        return Oracle(env)
    if name == "pg":
        return PGBandit(seed=seed)
    if name == "rl2":
        return RL2(seed=seed)
    if name.startswith("fixed"):
        return Fixed(float(name[5:]))
    raise ValueError(name)


def run_stream(agent, env, objs, K):
    rows = []
    for o in objs:
        app = env.reset(o)
        agent.start_object(app)
        r = dict(family=o.family, success=0, broke=0, attempts=0, probes=0, pain=0.0, first_try=None,
                 mass=o.mass, friction=o.friction, break_force=o.break_force if np.isfinite(o.break_force) else -1.0,
                 trail=[])
        for _ in range(K + 1):                                    # a heft does not count as an attempt
            kind, F = agent.choose()
            env.reset(o)
            felt = env.attempt(**PROBE) if kind == "probe" else env.attempt(F, 0.3)
            out = agent.observe(kind, F, felt)
            r["pain"] += felt["pain"]
            r["trail"].append(dict(kind=kind, F=F, out=out, lifted=round(felt["lifted"], 3), heft=round(felt["heft"], 3),
                                   peak=round(felt["peak"] * 100, 2), slip=round(felt["slip"], 3)))
            if kind == "probe":
                r["probes"] += 1
                if out == "broke":
                    r["broke"] = 1; break
                continue
            r["attempts"] += 1
            if r["first_try"] is None:
                r["first_try"] = out
            if out == "held":
                r["success"] = 1; break
            if out == "broke":
                r["broke"] = 1; break
            if r["attempts"] >= K:
                break
        if hasattr(agent, "end_object"):
            agent.end_object(r["success"], r["attempts"], r["probes"])
        rows.append(r)
    return rows


def summary(rows):
    a = lambda k: float(np.mean([r[k] for r in rows])) if rows else float("nan")
    return dict(n=len(rows), success=a("success"), broke=a("broke"), attempts=a("attempts"), probes=a("probes"),
                first_try_held=float(np.mean([r["first_try"] == "held" for r in rows])) if rows else float("nan"),
                pain=a("pain"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="+", default=["mu2", "visual", "oracle", "fixed10"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--dev", type=int, default=60)
    ap.add_argument("--test", type=int, default=30)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--train", type=int, default=3000, help="development objects the RL baselines TRAIN on before freezing")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    known = [f for f in FAMILIES if not f.name.startswith("jar")]
    jars = [f for f in FAMILIES if f.name.startswith("jar")]
    res = {}
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        dev = [sample_object(FAMILIES[i], rng) for i in rng.integers(0, len(FAMILIES), args.dev)]
        tests = {"familiar": [sample_object(known[i], rng) for i in rng.integers(0, len(known), args.test)],
                 "lookalike_jars": [sample_object(jars[i], rng) for i in rng.integers(0, len(jars), args.test)],
                 "novel": [sample_object(NOVEL[i], rng) for i in rng.integers(0, len(NOVEL), args.test)]}
        for name in args.agents:
            env = MUBenchEnv(seed)
            agent = make(name, env, seed)
            t0 = time.time()
            out = {}
            if hasattr(agent, "train_mode"):                       # RL: train on many objects, then freeze
                trng = np.random.default_rng(10_000 + seed)
                train = [sample_object(FAMILIES[i], trng) for i in trng.integers(0, len(FAMILIES), args.train)]
                agent.train_mode = True
                tr = run_stream(agent, env, train, args.K)
                agent.train_mode = False
                out["train_last500"] = summary(tr[-500:])
                out["train_curve"] = [float(np.mean([x["success"] for x in tr[i:i + 100]])) for i in range(0, len(tr), 100)]
            dev_rows = run_stream(agent, env, dev, args.K)
            out["dev"] = summary(dev_rows); out["dev_rows"] = dev_rows
            for k, objs in tests.items():
                rows = run_stream(agent, env, objs, args.K)
                out[k] = summary(rows); out[k + "_rows"] = rows
                out[k]["by_family"] = {f: summary([r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})}
            out["seconds"] = time.time() - t0
            res.setdefault(name, []).append(out)
            print(f"[{name} seed {seed}] " + " | ".join(f"{k}: succ {v['success']:.2f} brk {v['broke']:.2f} att {v['attempts']:.2f} probe {v['probes']:.2f}"
                                                    for k, v in out.items() if isinstance(v, dict) and "success" in v) + f" | {out['seconds']:.0f}s", flush=True)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        json.dump(res, open(Path(args.out) / f"mubench_seeds{'-'.join(map(str, args.seeds))}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
