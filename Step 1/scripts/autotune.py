"""Autotune the throughput knobs on the ACTUAL gpu, then hold the sample budget fixed (ADR-E36).

Why this exists: one update does ~280 GFLOPs of real arithmetic. On an A100 (≈19 TFLOP/s fp32) that is
~15 ms of compute, yet a measured update took 3.92 s — under 1% utilisation. The work is not the
bottleneck; the number of separate kernel launches is. Three knobs change that, and which one wins
cannot be measured on a laptop (there, the same replay is compute-bound and chunk size makes no
difference at all: 9.0 s vs 9.3 s across chunk 16..64):

  num_envs  more environments ride along inside the SAME 128 sequential rollout steps
  chunk     smaller replay chunks -> fewer sequential GRU calls, each on a bigger batch
  compile   torch.compile fuses the per-step ops into fewer kernels

Sample budget is held fixed: raising num_envs by k cuts updates_per_gen by k, so total transitions
(updates x num_envs x rollout_len) and the per-env parent's sample count (updates/update_every x
num_envs) are both unchanged. Only wall-clock changes.

Writes the winning config to <out>/tuned.json for the later stages to read.
"""
from __future__ import annotations

import argparse, copy, json, time
from pathlib import Path
import torch, yaml


def time_update(raw, cfg_world, B, chunk, compile_on, device, n=2):
    import sys
    sys.path.insert(0, ".")
    from step1.world.batched import BatchedWorld
    from step1.agent.child import ChildEmergent
    a = copy.deepcopy(raw["child"]); a["ppo"] = dict(a["ppo"])
    a["ppo"]["chunk"] = chunk; a["ppo"]["burn_in"] = min(int(a["ppo"].get("burn_in", 8)), chunk // 2)
    w = BatchedWorld(cfg_world, B, seed=5)
    c = ChildEmergent(a, w, seed=5, rollout_len=int(raw["world"]["rollout_len"]), device=device)
    if compile_on:
        try:
            c.perception = torch.compile(c.perception); c.actor = torch.compile(c.actor)
        except Exception as e:
            return None, f"compile failed: {type(e).__name__}"
    c.attach(w.reset(5))
    try:
        c.update(w, 0.06, 1.0, 0.97)                      # warm / compile
        if device != "cpu":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n):
            c.update(w, 0.06, 1.0, 0.97)
        if device != "cpu":
            torch.cuda.synchronize()
        return (time.time() - t0) / n, None
    except torch.cuda.OutOfMemoryError:
        return None, "OOM"
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"[:60]
    finally:
        del c, w
        if device != "cpu":
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/step1.yaml")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/tune")
    ap.add_argument("--parallel-share", type=int, default=12,
                    help="how many runs will share this gpu; memory is budgeted per run")
    args = ap.parse_args()
    import sys
    sys.path.insert(0, ".")
    from step1.config import WorldConfig
    raw = yaml.safe_load(open(args.config))
    cfgw = WorldConfig.from_yaml(args.config)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    B0 = int(raw["world"]["num_envs"]); U0 = int(raw["dynasty"]["updates_per_gen"]); T = int(raw["world"]["rollout_len"])
    total_mem = (torch.cuda.get_device_properties(0).total_memory / 2**20) if args.device != "cpu" else 0
    print(f"card: {torch.cuda.get_device_name(0) if args.device!='cpu' else 'cpu'}  {total_mem:.0f} MiB")
    print(f"baseline config B={B0} updates/gen={U0} -> {B0*U0*T:,} transitions per generation (held FIXED)\n")
    rows = []
    print(f"{'B':>6} {'chunk':>6} {'compile':>8} {'s/update':>9} {'updates/gen':>12} {'gen wall-clock':>15} {'note':>18}")
    for B in (B0, B0 * 2, B0 * 4):
        if total_mem and B * 2.8e3 / B0 * args.parallel_share > total_mem * 0.85:
            print(f"{B:>6} {'-':>6} {'-':>8} {'skip':>9} {'':>12} {'':>15} {'would not fit x'+str(args.parallel_share):>18}")
            continue
        for chunk in (int(raw["child"]["ppo"].get("chunk", 32)), 16):
            for comp in (False, True):
                dt, err = time_update(raw, cfgw, B, chunk, comp, args.device)
                if dt is None:
                    print(f"{B:>6} {chunk:>6} {str(comp):>8} {'-':>9} {'':>12} {'':>15} {err:>18}")
                    continue
                U = max(1, round(U0 * B0 / B))
                wall = dt * U
                rows.append(dict(B=B, chunk=chunk, compile=comp, s_per_update=dt, updates=U, gen_seconds=wall))
                print(f"{B:>6} {chunk:>6} {str(comp):>8} {dt:>9.2f} {U:>12} {wall/60:>13.1f}m {'':>18}")
    if not rows:
        print("\nno configuration ran; keeping the defaults"); return
    best = min(rows, key=lambda r: r["gen_seconds"])
    base = next((r for r in rows if r["B"] == B0 and not r["compile"]), rows[0])
    print(f"\nBEST: B={best['B']} chunk={best['chunk']} compile={best['compile']} "
          f"-> {best['gen_seconds']/60:.1f} min/generation vs baseline {base['gen_seconds']/60:.1f} min "
          f"({base['gen_seconds']/best['gen_seconds']:.2f}x), same sample budget")
    json.dump(dict(best=best, all=rows, baseline=base), open(out / "tuned.json", "w"), indent=1)
    print(f"written to {out}/tuned.json")


if __name__ == "__main__":
    main()
