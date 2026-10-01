"""Probe already-trained children from their checkpoints, without retraining (math/15 understanding battery).

  python scripts/run_probes.py --config CFG --runs results/pem_ckpt/runs --arms pem_parallel_stable --seeds 0 1 \
      --probe-set und --device cuda [--envs 256]

For each arm/seed: builds the child exactly as run_sweep.py does for its probes, loads <runs>/<arm>/vanilla_seed<s>.pt,
runs the probe set with weights frozen, and writes <runs>/<arm>/vanilla_seed<s>_<probe-set>.json. Resumable: an existing
output file is skipped.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
import torch, yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from step1.config import WorldConfig                    # noqa: E402
from step1.world.batched import BatchedWorld            # noqa: E402
from step1.agent.child import ChildEmergent             # noqa: E402
from step1.analysis.probes import und_probes            # noqa: E402
from run_sweep import ARMS                              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", required=True, help="directory holding <arm>/vanilla_seed<s>.pt")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--probe-set", default="und", choices=["und"])
    ap.add_argument("--envs", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    raw = yaml.safe_load(open(args.config))
    for arm in args.arms:
        spec = ARMS[arm]
        for seed in args.seeds:
            d = Path(args.runs) / arm; ck_path = d / f"{spec['method']}_seed{seed}.pt"
            out_path = d / f"{spec['method']}_seed{seed}_{args.probe_set}.json"
            if out_path.exists():
                print(f"[skip] {out_path} exists", flush=True); continue
            if not ck_path.exists():
                sys.exit(f"missing checkpoint {ck_path}")
            t0 = time.time()
            ck = torch.load(ck_path, weights_only=False, map_location="cpu")
            wcfg = WorldConfig.from_yaml(args.config, spec.get("world", {}))
            B = args.envs or raw["world"]["num_envs"]; T = raw["world"]["rollout_len"]
            ew = BatchedWorld(wcfg, B, seed=seed + 100_000, device="cpu")
            acfg_run = raw["child"]
            for k, v in spec.get("child", {}).items():
                acfg_run = dict(acfg_run); acfg_run[k] = {**acfg_run.get(k, {}), **v} if isinstance(v, dict) else v
            child = ChildEmergent(acfg_run, ew, seed=seed + 5, rollout_len=T, device=args.device)
            child.load(ck["child"]); child.attach(ew.reset(seed + 5))
            res = und_probes(child, wcfg, B, seed=seed)
            json.dump(res, open(out_path, "w"), indent=1, default=float)
            print(f"[done] {arm} seed {seed} {args.probe_set} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
