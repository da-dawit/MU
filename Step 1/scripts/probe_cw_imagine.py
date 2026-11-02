"""Does MU's imagination imagine a lift and a hold? (OBS 5.280; each life's world and hand models, picking's default
world, one light designed grip, imagined for H steps as Thinker.think does.)"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from step1.external import cw_think as TK
from step1.external.cw_objects import objects
import cw_objplan_test5 as T
import probe_cw_hold as PH
from step1.external.cw_client import CWPool
import cw_pilot as P
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out = {}
for s in range(5):
    wm = T.load_model(f"results/cw5_gut/models/s{s}/objworld.pt", dev); hand = T.load_hand(f"results/cw5_gut/models/s{s}/hand.pt", dev)
    W = 4; pool = CWPool(W, {"task_generator_id": "picking"}, P.WORLD); lay = pool.describe()
    O = T.start(pool, lay, "picking", ["P0"] * W, list(range(W))); ob = objects(O, lay)
    mind = TK.Thinker(wm, hand, TK.Memory(), W, device=dev, imagine_on=True); mind.reset(ob)
    rows = []
    for w in range(W):
        p, sg, _ = PH.grip_plan(mind, ob, w, 0.0075 + 0.0025 * w, 0.15, 2)
        rows.append((p, sg))
    Pl = mind._plan([r[0] for r in rows], [r[1] for r in rows])
    T_ = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    res = {}
    for H in (60, 150):
        dist, lifted, phase = TK.imagine(wm, hand, T_(ob["movable"]), T_(ob["fixed"]), T_(ob["tips"]), mind.home, Pl, H=H)
        res[H] = dict(dist=[round(float(x), 3) for x in dist], lifted=[bool(x) for x in lifted], phase=[int(x) for x in phase])
    # the imagined block height over time, H 150, world 0
    m, t = T_(ob["movable"]).clone(), T_(ob["tips"]).clone(); idx = torch.arange(W, device=dev)
    ph = torch.zeros(W, dtype=torch.long, device=dev); n_in = torch.zeros_like(ph); rest = m[idx, Pl.block, 5].clone(); zs = []
    with torch.no_grad():
        for _ in range(150):
            blk = m[idx, Pl.block]
            tgt, nxt, _, _ = TK.controller(ph, n_in, Pl, blk, t, mind.home, rest)
            cmd = tgt - t.reshape(W, 9); dt = hand(m, T_(ob["fixed"]), t, cmd).mean(0); d = wm(m, T_(ob["fixed"]), t, cmd)
            m = TK.step_objects(m, d.mean(0)); t = t + dt
            n_in = torch.where(nxt == ph, n_in + 1, torch.zeros_like(n_in)); ph = nxt
            zs.append((int(ph[0]), round(float(m[0, Pl.block[0], 5]), 4)))
    res["trajectory_w0"] = zs[::10]
    out[s] = res; pool.close()
    print(f"life {s}: H60 lifted {res[60]['lifted']} dist {res[60]['dist']}; H150 lifted {res[150]['lifted']} dist {res[150]['dist']}", flush=True)
    print(f"   imagined (phase, block z) every 10 steps, world 0: {res['trajectory_w0']}", flush=True)
json.dump(out, open("results/cw5_probe_hold/imag_probe.json", "w"), indent=1)
