"""Where a grown MU's energy goes at test, and which mental acts it takes (a cheap check before reading a full test).

  PYTHONPATH=. /venv/main/bin/python scripts/diag_test5.py --life results/cw_life5_g0 --task pushing \\
      --mind '{...}' [--arms emotion,fixed] [--protocols P0,P8] [--final 16]

Same mind, body, seeds and protocols as cw_test5.py (its first `final` episodes), so the numbers pair with the full test.
Per protocol and arm: last fractional success, end energy, deaths; the energy budget per robot (basal, effort, thinking,
food, calls, meals); and how often each mental act was chosen, calls split by energy (below / above 0.5).
"""
from __future__ import annotations

import argparse, copy, gc, json, os, pickle, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu2 as M                                         # noqa: E402
from step1.external import cw_mu4 as M4                                        # noqa: E402
import cw_pilot as P                                                           # noqa: E402
from cw_run2 import PROTOCOLS                                                  # noqa: E402
from cw_life5 import live                                                      # noqa: E402


def watch_body(body):
    """Wrap body.step: add up each term of the energy change, per robot, while it lives."""
    acc = {k: np.zeros(body.E) for k in ("basal", "effort", "think", "food", "calls", "meals")}
    step = body.step

    def wrapped(O, A, O2, sense, fs, think, call=None, fed=None, soothe=None):
        p, on = body.p, body.alive.astype(np.float64)
        acc["basal"] += on * p.delta0
        acc["effort"] += on * p.k_m * body.effort(O, A, sense).sum(-1)
        acc["think"] += on * p.k_t * np.asarray(think)
        acc["food"] += on * p.k_f * np.asarray(fs)
        acc["calls"] += on * p.k_c * (np.zeros(body.E) if call is None else np.asarray(call, float))
        acc["meals"] += on * (np.zeros(body.E) if fed is None else np.asarray(fed, float))
        return step(O, A, O2, sense, fs, think, call=call, fed=fed, soothe=soothe)
    body.step = wrapped
    return acc


def watch_acts(mind, body):
    """Wrap mind._decide: keep each decision's acts with the energy and life at that moment."""
    seen = []
    decide = mind._decide

    def wrapped(s0, gp, age):
        decide(s0, gp, age)
        seen.append((mind.acts.copy(), body.e.copy(), body.alive.copy()))
    mind._decide = wrapped
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--life", default="results/cw_life5_g0")
    ap.add_argument("--task", default="pushing")
    ap.add_argument("--mind", default="{}")
    ap.add_argument("--arms", default="emotion,fixed")
    ap.add_argument("--protocols", default="P0,P8")
    ap.add_argument("--final", type=int, default=16)
    ap.add_argument("--ep", type=int, default=250)
    ap.add_argument("--compile", default="default")
    ap.add_argument("--out", default="", help="a json file for the numbers (default <life>/diag_test5_<task>.json)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.backends.cuda.matmul.allow_tf32 = True
    m = M.load_model(os.path.join(a.life, "model.pt"), dev)
    ck = torch.load(os.path.join(a.life, "mind4.pt"), map_location=dev)
    affect = M4.load_affect(ck, dev)
    bsense = M4.BodySense().to(dev); bsense.load_state_dict(ck["bodysense"])
    doubt = M4.Doubt(affect.dh + 8).to(dev); doubt.load_state_dict(ck["doubt"])
    bp = M4.BodyParams(**ck.get("body_task", {}).get(a.task, ck["body"]))
    mc = pickle.load(open(os.path.join(a.life, "memory_caregiver.pkl"), "rb"))
    MK = json.loads(a.mind)
    out_f = a.out or os.path.join(a.life, f"diag_test5_{a.task}.json")
    res = json.load(open(out_f)) if os.path.exists(out_f) else {}
    pool = CWPool(a.final, {"task_generator_id": a.task}, P.WORLD)
    rng = np.random.default_rng(0)
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    for arm in a.arms.split(","):
        for pr in a.protocols.split(","):
            t0 = time.time(); body = M4.Body(a.final, bp); body.standard()
            mind = M4.Mind4(m, dev, a.final, affect=affect, bodysense=bsense, memory=copy.deepcopy(mc["memory"]),
                            doubt=doubt, body_p=bp, fixed=arm in ("fixed", "fixed_deep"),
                            fixed_acts=[len(M4.THINK) - 1] + M4.DEFAULT_ACTS[1:] if arm == "fixed_deep" else None,
                            lam_body=ck.get("lam_body", 50.0), compile=a.compile or None, rule=arm == "rule",
                            seed=1000 + PROTOCOLS.index(pr), explore=False, **MK)
            acc = watch_body(body); seen = watch_acts(mind, body)
            F, _, _, st = live(pool, a.task, mind, body, M4.LifeRecorder(a.final), None, rng, [pr] * a.final,
                               [10_000 * PROTOCOLS.index(pr) + j for j in range(a.final)], a.ep, 0.0, log=lambda *x: None)
            acts = np.stack([s[0] for s in seen]); e = np.stack([s[1] for s in seen]); on = np.stack([s[2] for s in seen])
            share = {name: [float(((acts[..., j] == k) & on).sum() / max(on.sum(), 1)) for k in range(n)]
                     for j, (name, n) in enumerate(M4.FACTORS)}
            low, high = on & (e < 0.5), on & (e >= 0.5)
            call = acts[..., 4] == 1
            r = dict(last=float(F[:, -1].mean()), energy=float(body.e.mean()), deaths=int(st["deaths"]),
                     think=float(st["think"]), budget={k: float(v.mean()) for k, v in acc.items()}, acts=share,
                     call_low_energy=float((call & low).sum() / max(low.sum(), 1)),
                     call_high_energy=float((call & high).sum() / max(high.sum(), 1)),
                     low_energy_share=float(low.sum() / max(on.sum(), 1)), seconds=round(time.time() - t0))
            res.setdefault(arm, {})[pr] = r
            json.dump(res, open(out_f, "w"), indent=1)
            b = r["budget"]
            log(f"{a.task} {arm:10s} {pr:4s}: last fs {r['last']:.3f} | energy {r['energy']:.2f} | deaths {r['deaths']} | "
                f"think {r['think']:.2f} | {r['seconds']}s")
            log(f"   energy per robot: basal -{b['basal']:.3f} effort -{b['effort']:.3f} thinking -{b['think']:.3f} "
                f"calls -{b['calls']:.3f} food +{b['food']:.3f} meals +{b['meals']:.3f}")
            log("   acts: " + " | ".join(f"{k} " + "/".join(f"{x:.2f}" for x in v) for k, v in share.items()))
            log(f"   calls: {r['call_low_energy']:.2f} of decisions below energy 0.5 ({r['low_energy_share']:.2f} of all), "
                f"{r['call_high_energy']:.2f} above")
            del mind._decide, body.step                # the wrappers hold the mind in a cycle: break it, so its recorded
            del mind; gc.collect()                     # CUDA graphs go now, never during a later capture (OBS 5.142)
    pool.close()


if __name__ == "__main__":
    main()
