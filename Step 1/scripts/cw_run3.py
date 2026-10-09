"""MU v3 on CausalWorld pushing (OBS 5.88): imagination guided by one-shot memory, budgeted by emotion.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_run3.py --model results/cw_mu2/model.pt --out results/cw_mu3

The learned body-and-world model of v2.1 is kept fixed, so only memory and the budget differ. Practice fills the plan
memory (space A, half P10, half P10d; seeds from 2,000,000). Test: CausalWorld's protocols P0-P11, `--eps` episodes each,
seeds 10_000*i + j (paired with v2.1's first episodes), memory frozen (no writing) so every arm meets the same MU.
Arms: memory + emotion budget | memory + a budget set by familiarity only | memory + full imagination always.
Reported: CausalWorld's metrics and imagination compute (imagined states per decision, share of full imagination).
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu2 as M2                                        # noqa: E402
from step1.external import cw_mu3 as M3                                        # noqa: E402
import cw_pilot as P                                                           # noqa: E402
from cw_run2 import episode, metrics, PROTOCOLS                                # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="results/cw_mu2/model.pt")
    ap.add_argument("--out", default="results/cw_mu3")
    ap.add_argument("--workers", type=int, default=256)
    ap.add_argument("--fill", type=int, default=2, help="practice rounds that fill the memory")
    ap.add_argument("--eps", type=int, default=100)
    ap.add_argument("--arms", default="budget,familiar,full")
    ap.add_argument("--compile", default="default")
    ap.add_argument("--mind", default="{}", help="JSON: how MU acts (synergy, H, aim, ...) for practice and test")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    MK = json.loads(a.mind)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(3); torch.manual_seed(3)
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(*x):
        line = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    ck = torch.load(a.model, map_location=dev)
    m = M2.BodyWorld(dz=ck.get("dz", M2.DZ), split=bool(ck.get("split", False))).to(dev); m.load_state_dict(ck["model"])
    mem = M3.PlanMemory(dev, M3.DK_BASE + m.dz, H=MK.get("H", 12))
    pool = CWPool(a.workers, P.TASK, P.WORLD)
    for r in range(a.fill):
        seeds = list(range(2_000_000 + r * a.workers, 2_000_000 + (r + 1) * a.workers))
        names = ["P10" if i % 2 else "P10d" for i in range(a.workers)]
        mind = M3.Mind3(m, dev, a.workers, memory=mem, write=True, budget=False, compile=a.compile or None,
                        **{**MK, "N": 250, "iters": 3, "elite": 25})
        t0 = time.time()
        F, _ = episode(pool, names, seeds, lambda O: mind.act(O, noise=0.003, rng=rng), mind.observe)
        log(f"practice {r + 1}: memory {mem.n} entries ({int((mem.G[:mem.n] > 0.05).sum())} with progress) | "
            f"last fs {F[:, -1].mean():.3f} | {time.time() - t0:.0f}s")
    pool.close()
    torch.save(mem.state_dict(), os.path.join(a.out, "memory.pt"))
    arms = {"budget": dict(budget=True, emo_budget=True), "familiar": dict(budget=True, emo_budget=False),
            "full": dict(budget=False)}
    res = {}
    tp = CWPool(a.eps, P.TASK, P.WORLD)
    for arm in a.arms.split(","):
        res[arm] = {}
        for i, pr in enumerate(PROTOCOLS):
            t0 = time.time()
            mind = M3.Mind3(m, dev, a.eps, memory=mem, write=False, compile=a.compile or None, **{**MK, **arms[arm]})
            F, _ = episode(tp, [pr] * a.eps, [10_000 * i + j for j in range(a.eps)], lambda O: mind.act(O), mind.observe)
            r = metrics(F); ev, share = mind.compute()
            res[arm][pr] = {k: [float(x) for x in v] for k, v in r.items()}
            res[arm][pr].update(evals_per_decision=ev, full_share=share, seconds=time.time() - t0, jumps=mind.log["jumps"])
            log(f"{arm:9s} {pr:4s}: last fs {r['last'].mean():.3f} | full {r['full'].mean():.3f} | >0.9 {np.mean(r['last'] > 0.9):.2f}"
                f" | imagined states/decision {ev / 1e3:.0f}k, full imagination {share:.2f} | {time.time() - t0:.0f}s")
            json.dump(res, open(os.path.join(a.out, "protocols.json"), "w"))
    tp.close()
    for arm in res:
        log(f"{arm}: mean last fs {np.mean([np.mean(res[arm][p]['last']) for p in PROTOCOLS]):.3f} | imagined states/decision "
            f"{np.mean([res[arm][p]['evals_per_decision'] for p in PROTOCOLS]) / 1e3:.0f}k")
    log("done")


if __name__ == "__main__":
    main()
