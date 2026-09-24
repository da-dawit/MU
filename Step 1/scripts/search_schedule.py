"""Population search over curriculum SCHEDULES (ADR-E27).

Sweep 5 showed the best curriculum found by anything is a hand-written entropy anneal
(0.10 -> 0.02, level -0.271), beating every constant and every learned/random parent, while a
properly-updated policy-gradient parent (150 updates) could not find it. Deterministic schedules
have low seed variance (+-0.002..0.011 in sweep 5), so candidates can be RANKED from one seed —
which is what a population method needs, and what policy gradient could not exploit.

Method: cross-entropy method / truncation selection.
  round 1: N schedules sampled from a broad prior, 1 seed each
  round r: take the top K, perturb each into N/K children (Gaussian, shrinking sigma)
Scored on deployed level. No probes, no traces (speed). The winner is then validated on 5 seeds.

Run ON the box:
  PYTHONPATH=. python scripts/search_schedule.py --rounds 2 --n 20 --parallel 20 --out results/search
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

# search space: [low, high] for the START and END of each knob. Entropy is allowed well past the old
# 0.10 ceiling, because 0.10 was the ceiling of the winning arm and may itself be the binding limit.
SPACE = {
    "ent":   ((0.02, 0.30), (0.005, 0.10)),     # (start range, end range)
    "lr":    ((0.5, 2.0), (0.3, 1.5)),
    "gamma": ((0.95, 0.999), (0.95, 0.999)),
}
SIGMA0 = {"ent": (0.06, 0.02), "lr": (0.35, 0.25), "gamma": (0.012, 0.012)}


def sample(rng) -> dict:
    return {k: [float(rng.uniform(*SPACE[k][0])), float(rng.uniform(*SPACE[k][1]))] for k in SPACE}


def perturb(c: dict, rng, shrink: float) -> dict:
    out = {}
    for k in SPACE:
        lo0, hi0 = SPACE[k][0]; lo1, hi1 = SPACE[k][1]
        s0, s1 = (x * shrink for x in SIGMA0[k])
        out[k] = [float(np.clip(c[k][0] + rng.normal(0, s0), lo0, hi0)),
                  float(np.clip(c[k][1] + rng.normal(0, s1), lo1, hi1))]
    return out


def run_one(cand: dict, tag: str, cfg: str, out: Path, seed: int, device: str) -> str:
    """One candidate as a subprocess. Returns the shell command."""
    spec = json.dumps({"method": "vanilla", "parent": {"schedule": cand}})
    (out / "specs").mkdir(parents=True, exist_ok=True)
    (out / "specs" / f"{tag}.json").write_text(spec)
    py = "/venv/main/bin/python" if os.path.exists("/venv/main/bin/python") else sys.executable
    # NO quotes anywhere: xargs does its own quote processing and would strip them.
    return (f'{py} scripts/run_sweep.py --config {cfg} --arm-json-file {out}/specs/{tag}.json '
            f'--arm-name {tag} --seeds {seed} --device {device} --threads 2 --out {out} --trace-rollouts 0 '
            f'> {out}/logs/{tag}.log 2>&1')


def score(out: Path, tag: str) -> float:
    for f in (out / tag).glob("*_seed*.json"):
        if f.name.endswith(("_criteria.json", "_probes.json")):
            continue
        try:
            return float(json.load(open(f))["deployed"]["level"])
        except Exception:
            pass
    return float("-inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/step1.yaml")
    ap.add_argument("--out", default="results/search")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--parallel", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--init-from", default=None, help="history.json of a previous search: seed the population from its elites")
    ap.add_argument("--shrink", type=float, default=None, help="override the perturbation scale")
    args = ap.parse_args()
    out = Path(args.out); (out / "logs").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    history = []
    if args.init_from:
        prev = json.load(open(args.init_from))
        elite = [e["cand"] for e in prev[-1][:args.top]]
        sh = args.shrink if args.shrink is not None else 0.3
        pop = [perturb(elite[i % len(elite)], rng, sh) for i in range(args.n)]
        print(f"seeded from {args.init_from}: {len(elite)} elites, shrink {sh}", flush=True)
    else:
        pop = [sample(rng) for _ in range(args.n)]
    for r in range(1, args.rounds + 1):
        tags = [f"r{r}c{i:02d}" for i in range(len(pop))]
        cmds = [run_one(c, t, args.config, out, args.seed, args.device) for c, t in zip(pop, tags)]
        (out / f"cmds_r{r}.sh").write_text("\n".join(cmds) + "\n")
        t0 = time.time()
        print(f"[round {r}] launching {len(cmds)} candidates, {args.parallel}-wide", flush=True)
        subprocess.run(f"xargs -P {args.parallel} -I CMD bash -c CMD < {out}/cmds_r{r}.sh", shell=True)
        scored = sorted(((score(out, t), t, c) for t, c in zip(tags, pop)), key=lambda x: -x[0])
        n_bad = sum(1 for sc, _, _ in scored if sc == float("-inf"))
        if n_bad:
            print(f"[round {r}] {n_bad}/{len(scored)} candidates produced NO result — aborting; see {out}/logs/", flush=True)
            for sc, t, _ in scored:
                if sc == float("-inf"):
                    print(f"   --- {t} ---"); print((out / "logs" / f"{t}.log").read_text()[-600:], flush=True)
                    break
            sys.exit(1)
        print(f"[round {r}] done in {(time.time()-t0)/60:.0f} min", flush=True)
        for sc, t, c in scored[:6]:
            print(f"   {t} level={sc:+.4f}  ent {c['ent'][0]:.3f}->{c['ent'][1]:.3f}  "
                  f"lr {c['lr'][0]:.2f}->{c['lr'][1]:.2f}  gamma {c['gamma'][0]:.4f}->{c['gamma'][1]:.4f}", flush=True)
        history.append([{"tag": t, "level": sc, "cand": c} for sc, t, c in scored])
        json.dump(history, open(out / "history.json", "w"), indent=1)
        if r < args.rounds:
            elite = [c for _, _, c in scored[:args.top]]
            shrink = 0.5 ** (r - 1) * 0.6
            pop = [perturb(elite[i % len(elite)], rng, shrink) for i in range(args.n)]
    best = history[-1][0]
    json.dump(best, open(out / "best.json", "w"), indent=1)
    print(f"\nBEST: level={best['level']:+.4f}  {json.dumps(best['cand'])}")


if __name__ == "__main__":
    main()
