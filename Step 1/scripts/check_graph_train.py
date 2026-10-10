"""Graph training == eager training? And how much faster? (OBS 5.110; on a box, from "Step 1": PYTHONPATH=. python scripts/check_graph_train.py)"""
import copy, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from step1.external import cw_mu2 as M
from step1.external.cw_mu import D_CQ, D_SIZE, NS

dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = False
rng = np.random.default_rng(0)


def data(n):
    S = rng.normal(0, 0.05, (n, NS)).astype(np.float32)
    q = rng.normal(0, 1, (n, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True); S[:, D_CQ] = q
    S[:, D_SIZE] = 0.065
    S2 = S + rng.normal(0, 0.002, S.shape).astype(np.float32)
    q2 = S2[:, D_CQ]; S2[:, D_CQ] = q2 / np.linalg.norm(q2, axis=1, keepdims=True); S2[:, D_SIZE] = 0.065
    A = (S[:, 18:27] + rng.normal(0, 0.01, (n, 9))).astype(np.float32)
    return {"S": S, "A": A, "S2": S2, "EP": np.arange(n) // 250}


def fresh_model(D):
    torch.manual_seed(0)
    m = M.BodyWorld(dz=M.DZ, split=True).to(dev)
    Z = torch.nn.Parameter(torch.zeros(int(D["EP"].max()) + 1, M.DZ, device=dev))
    M.train(m, Z, D, dev, epochs=1, fresh=True, log=lambda *x: None, graph=False)   # normalizers + a first fit
    return m, Z


# 1. exactness: unroll 0, one epoch whose batches divide evenly -> the very same steps, eager and recorded
D = data(53894)                                   # 5% validation leaves 51,200 = 50 x 1024 to train on
m0, Z0 = fresh_model(D)
res = {}
for gr in (False, True):
    m, Z = copy.deepcopy(m0), torch.nn.Parameter(Z0.detach().clone())
    out = M.train(m, Z, D, dev, epochs=1, seed=5, log=lambda *x: None, graph=gr)
    res[gr] = (m, Z, out)
diff = max(float((p - q).abs().max()) for p, q in zip(res[False][0].parameters(), res[True][0].parameters()))
dz = float((res[False][1] - res[True][1]).abs().max())
print(f"exactness: max |param eager - graph| {diff:.2e}, |Z| {dz:.2e}; val eager {res[False][2]['cube pos (felt)']:.4f} "
      f"graph {res[True][2]['cube pos (felt)']:.4f}", flush=True)

# 2. speed, with imagination's unrolled error and salience, as in a life
D = data(256_000); m0, Z0 = fresh_model(D)
for gr in (False, True):
    m, Z = copy.deepcopy(m0), torch.nn.Parameter(Z0.detach().clone())
    torch.cuda.synchronize(); t0 = time.time()
    out = M.train(m, Z, D, dev, epochs=2, seed=7, salience=0.5, unroll=4, log=lambda *x: None, graph=gr)
    torch.cuda.synchronize(); dt = time.time() - t0
    print(f"{'graph' if gr else 'eager'}: 2 epochs (unroll 4, salience 0.5) on 256k in {dt:.1f}s; val cube pos "
          f"{out['cube pos (felt)']:.4f} rot {out['cube rot (felt)']:.4f} tips {out['tips (felt)']:.4f}", flush=True)
# 3. no-unroll speed (the fresh fit)
for gr in (False, True):
    m, Z = copy.deepcopy(m0), torch.nn.Parameter(Z0.detach().clone())
    torch.cuda.synchronize(); t0 = time.time()
    M.train(m, Z, D, dev, epochs=2, seed=7, log=lambda *x: None, graph=gr)
    torch.cuda.synchronize(); print(f"{'graph' if gr else 'eager'}: 2 epochs (no unroll) {time.time() - t0:.1f}s", flush=True)
