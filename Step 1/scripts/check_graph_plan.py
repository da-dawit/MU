"""Graph imagination == eager imagination? And how much faster? (OBS 5.110; on a box, from "Step 1": PYTHONPATH=. python scripts/check_graph_plan.py)"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from step1.external import cw_mu2 as M
from step1.external.cw_mu import NS, D_CQ, D_SIZE, D_CPOS, D_TIP

dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = True
torch.manual_seed(0)
m = M.BodyWorld(dz=M.DZ, split=True).to(dev)
for ens in (m.body, m.world):                     # plausible normalizers: small outputs
    ens.sd_out.fill_(0.01)


def states(E):
    g = torch.Generator().manual_seed(E)
    s = torch.zeros(E, NS)
    s[:, :18] = torch.randn(E, 18, generator=g) * 0.1
    c = torch.cat([torch.rand(E, 2, generator=g) * 0.2 - 0.1, torch.full((E, 1), 0.0325)], 1)
    s[:, D_CPOS] = c
    s[:, D_TIP] = (c[:, None] + torch.randn(E, 3, 3, generator=g) * 0.05).flatten(1)
    q = torch.randn(E, 4, generator=g); s[:, D_CQ] = q / q.norm(dim=1, keepdim=True)
    s[:, D_SIZE] = 0.065
    gp = torch.cat([torch.rand(E, 2, generator=g) * 0.2 - 0.1, torch.full((E, 1), 0.0325)], 1)
    gq = torch.randn(E, 4, generator=g); gq = gq / gq.norm(dim=1, keepdim=True)
    aim = c[:, None] + torch.randn(E, 3, 3, generator=g) * 0.03
    jumping = torch.rand(E, generator=g) < 0.3
    return [x.to(dev) for x in (s, gp, gq, aim)] + [jumping.to(dev)]


def run(E, N, iters, elite, graph, reps):
    os.environ["MU_GRAPH"] = "1" if graph else "0"
    im = M.Imagine(m, dev, H=24, N=N, iters=iters, elite=elite, compile="default", synergy=True, tip_near=0.02,
                   rot_near=0.03, w_rot_near=1.0, k_plan=3)
    s, gp, gq, aim, jumping = states(E)
    z = torch.zeros(E, M.DZ, device=dev); risk = torch.zeros(E, device=dev)
    outs = []
    for r in range(reps + 2):
        if r == 2:
            torch.cuda.synchronize(); t0 = time.time()
        torch.manual_seed(100 + r); im.mean = None
        tgt, err = im.plan(s, gp, gq, z, risk, aim, jumping, False)
        outs.append((tgt.clone(), err.clone()))
    torch.cuda.synchronize()
    return outs, (time.time() - t0) / reps


for E, N, iters, elite in ((80, 400, 4, 50), (256, 250, 3, 25)):
    o_e, t_e = run(E, N, iters, elite, False, 6)
    o_g, t_g = run(E, N, iters, elite, True, 6)
    dt = max(float((a[0] - b[0]).abs().max()) for a, b in zip(o_e, o_g))
    de = max(float((a[1] - b[1]).abs().max()) for a, b in zip(o_e, o_g))
    print(f"E {E} N {N} iters {iters}: eager {t_e * 1000:.0f} ms/step, graph {t_g * 1000:.0f} ms/step "
          f"(x{t_e / t_g:.1f}); max |target diff| {dt:.2e} m, |err diff| {de:.2e}", flush=True)
print("peak GPU memory GB", torch.cuda.max_memory_allocated() / 1e9)
