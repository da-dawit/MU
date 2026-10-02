"""Run MU-1 (ADR-E48, math/16) in the Step-1 grid: no training — it lives, remembers, and is probed.

  python scripts/run_mu.py --config CFG --world stable --variant full --seeds 0 1 2 3 --out results/mu/runs [--envs 256]

A run = one life of --life-rollouts x 128 steps per env (memory, behaviour signatures, change rates and the felt memory of
jumps all learn by living; no weights exist), then a deployed evaluation (8 rollouts, traces kept for the level) and the
probes: burned once (math/13 G3 + math/14 P3), the understanding battery (math/15), and in the flip world the adaptation
probe with the link cut (math/14 P4). Output: <out>/mu_<variant>_<world>/mu_seed<s>.json, in run_sweep's format.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch, yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from step1.config import WorldConfig                        # noqa: E402
from step1.world.batched import BatchedWorld                # noqa: E402
from step1.mu.agent import MUAgent                          # noqa: E402
from step1.analysis.probes import burned_once, und_probes, adapt_probe   # noqa: E402
from step1.training.wandb_logger import WandbLogger         # noqa: E402

WORLDS = {"stable": dict(shaping=True, inv_switch_prob=0.0), "flip": dict(shaping=True, inv_switch_prob=1.0 / 1500)}
VARIANTS = {"full": {}, "nojump": dict(jump=False), "noanalogy": dict(analogy=False), "nolink": dict(em_link=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--world", choices=list(WORLDS), required=True)
    ap.add_argument("--variant", choices=list(VARIANTS), default="full")
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--envs", type=int, default=None)
    ap.add_argument("--life-rollouts", type=int, default=40)
    ap.add_argument("--out", default="results/mu/runs")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-probes", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    raw = yaml.safe_load(open(args.config))
    wcfg = WorldConfig.from_yaml(args.config, WORLDS[args.world])
    B = args.envs or raw["world"]["num_envs"]; T = raw["world"]["rollout_len"]
    mu_cfg = dict(raw.get("mu", {}), **VARIANTS[args.variant])
    d = Path(args.out) / f"mu_{args.variant}_{args.world}"; d.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        f = d / f"mu_seed{seed}.json"
        if f.exists():
            print(f"[skip] {f}", flush=True); continue
        t0 = time.time()
        wb = WandbLogger(project="igen-emergent-step1")
        wb.start(name=f"mu1_{args.variant}_{args.world}_s{seed}", group=f"mu1_{args.variant}_{args.world}", job_type="mu1",
                 config=dict(mu=dict(raw.get("mu", {}), **VARIANTS[args.variant]), world=args.world, envs=B, seed=seed),
                 tags=["mu1", args.variant, args.world])
        w = BatchedWorld(wcfg, B, seed=seed, device="cpu")
        agent = MUAgent(mu_cfg, w, seed=seed, rollout_len=T, device=args.device)
        agent.attach(w.reset(seed))
        curve = []
        for i in range(args.life_rollouts):                          # a life: no training, only living
            curve.append(float(-agent.rollout(w)["Dtil"].mean()))
            wb.log(i + 1, {"mu1/life_level": curve[-1]})
        ew = BatchedWorld(wcfg, B, seed=seed + 100_000, device="cpu")
        ev = agent.evaluate(ew, n_rollouts=8, greedy=True, with_traces=True, seed=seed + 5)
        D = ev.pop("traces")["Dtil"]
        res = dict(method="mu", variant=args.variant, world=args.world, seed=seed, n_params=0, curves=[dict(perf=curve)],
                   deployed=dict(level=ev["level"], deaths=ev["deaths"], mean_life=ev["mean_life"]),
                   trace_level=-float(D[256:1024].mean()) if D.shape[0] >= 512 else -float(D.mean()), config=mu_cfg)
        if not args.no_probes:
            probes = dict(BURN=burned_once(agent, wcfg, B, seed=seed), **und_probes(agent, wcfg, B, seed=seed))
            probes["M2"] = {f"haz{k}": burned_once(agent, wcfg, B, seed=seed, conds=("live",), haz_regime=k)["live"]
                            for k in (0, 1)}                  # M2 split by what the novel hazard resembles (OBS 5.49)
            if args.world == "flip":
                probes["ADAPT"] = adapt_probe(agent, wcfg, B, seed=seed, conds=[
                    "live", "live_emoff", "live_zlesion", "frozen", "sham_live", "poison_live", "poison_live_emoff"])
            res["probes"] = probes
        res["seconds"] = time.time() - t0
        json.dump(res, open(f, "w"), indent=1, default=float)
        summ = {"deployed/level": ev["level"], "deployed/mean_life": ev["mean_life"], "deployed/deaths": ev["deaths"]}
        P = res.get("probes", {})
        if "BURN" in P:
            summ.update({f"burn/{c}_repeat": P["BURN"][c]["contacts_after_first_per_env"] for c in P["BURN"]})
            summ["burn/first_approach"] = P["BURN"]["live"]["first_approach"]
        if "M2" in P:
            summ.update({f"m2/{k}_first_approach": v["first_approach"] for k, v in P["M2"].items()})
        wb.summary(summ); wb.log(args.life_rollouts + 1, summ); wb.finish()
        print(f"[done] mu_{args.variant}_{args.world} seed {seed}: life {curve[0]:+.3f} -> {curve[-1]:+.3f}, "
              f"deployed {ev['level']:+.4f}, {res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
