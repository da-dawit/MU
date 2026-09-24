"""Step 1 smoke test: gates V1-V3, then a tiny dynasty on the Mac.
Run: PYTHONPATH="Step 1" python "Step 1/scripts/smoke_test.py" [--gens 2] [--updates 20] [--envs 64]"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch, yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from step1.config import WorldConfig, default_config_path                    # noqa: E402
from step1.world.batched import BatchedWorld                                 # noqa: E402
from step1.agent.child import ChildEmergent                                  # noqa: E402
from step1.agent.parent import ParentLearned                                 # noqa: E402
from step1.training.gates import gate_v1_finite_difference, gate_v2_monte_carlo, gate_v3_isolation   # noqa: E402
from step1.training.dynasty import run_dynasty                               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(default_config_path()))
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--gens", type=int, default=2)
    ap.add_argument("--updates", type=int, default=20)
    ap.add_argument("--methods", nargs="+", default=["emergent", "vanilla"])
    ap.add_argument("--skip-gates", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(6)
    raw = yaml.safe_load(open(args.config))
    out = {}
    if not args.skip_gates:
        print("== gates ==")
        wcfg = WorldConfig.from_yaml(args.config)
        world = BatchedWorld(wcfg, 16, seed=0)
        child = ChildEmergent(raw["child"], world, seed=0, rollout_len=16, device=args.device)
        child.attach(world.reset(0))
        print(f"child params: {child.n_params:,} (budget {raw['child']['param_budget']:,})")
        child.update(world, 0.02, 1.0, 0.99)             # fills the buffer so parent_input replays real steps
        parent = ParentLearned(raw["child"]["mode"]["z_dim"])
        v1 = gate_v1_finite_difference(child, parent); print("V1 finite-difference:", json.dumps(v1))
        v2 = gate_v2_monte_carlo(); print("V2 Monte-Carlo:", json.dumps(v2))
        v3 = gate_v3_isolation(child, parent); print("V3 isolation:", json.dumps(v3))
        out["gates"] = dict(v1=v1, v2=v2, v3=v3, n_params=child.n_params)
        if not (v1["passed"] and v2["passed"] and v3["passed"]):
            print("GATES: FAIL"); json.dump(out, open("results/smoke.json", "w"), indent=1, default=float); sys.exit(1)
        print("GATES: PASS")
    print("== tiny dynasty ==")
    ov = dict(num_envs=args.envs, generations=args.gens, updates_per_gen=args.updates)
    for m in args.methods:
        t0 = time.time()
        res = run_dynasty(args.config, m, seed=0, overrides=ov, out_dir="results/smoke", trace_rollouts=1, device=args.device,
                          wandb_group="smoke", wandb_name=f"smoke_{m}", wandb_tags=["smoke"])
        wb = res.pop("_wb", None)
        if wb is not None: wb.finish()
        print(f"{m}: best_level={res['best_perf']:+.4f} deployed={res['deployed']} per_gen={[round(p['perf'], 4) for p in res['per_gen']]} {time.time() - t0:.0f}s")
        out[m] = dict(best_perf=res["best_perf"], deployed=res["deployed"], seconds=res["seconds"])
    Path("results").mkdir(exist_ok=True)
    json.dump(out, open("results/smoke.json", "w"), indent=1, default=float)
    print("SMOKE: DONE")


if __name__ == "__main__":
    main()
