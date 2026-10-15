"""MU v4 on CausalWorld's own protocols (ADR-E53; math/17 §5 B, C, M), every arm with the same standard body.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_test5.py --life results/cw_life5 --task pushing \\
      --mind '{...}' [--arms emotion,fixed,z_mean,z_shuffle,memory_off,link_off] [--final 100]

Arms:
  emotion     MU v4 as it grew: mental acts chosen by its emotion, memory in parallel
  fixed       the same mind and body acting with MU v2.4's default mental acts (the comparison at equal body)
  fixed_deep  the same, but always imagining at the deepest tier: equal or more compute than emotion (OBS 5.138)
  safe        emotion that leaves an act's default only when its heads agree another is better beyond their spread
              (--safe_kappa; OBS 5.149): safe policy improvement, for a committee of fits
  rule        the same, its mental acts set by a plain rule of thumb on the same body signals: deep thinking while
              energy >= 0.5, a call only when hungry and someone is there, a hold while touching (OBS 5.142)
  z_mean      emotion clamped to its mean (from the emotion arm's own run)       -- lesions (B; M3, M4)
  z_shuffle   emotion shuffled across robots
  memory_off  no recall, no anticipatory grip, no memory input to emotion
  link_off    emotion no longer sets memory's doubt
--task stacking2 (OBS 5.143): MU sees the block nearer the bottom goal as its cube and that goal as its goal (the
other block unseen), with pushing's body; CausalWorld scores the task itself (one block home = 0.5).
Every episode starts from the standard body (math/17 §1); no parent, no shifts at test. Seeds 10,000 i + j as
before, so every arm and every earlier MU is paired. Per protocol and arm: last fractional success per episode, the
imagination spent (think, relative to the default), energy and wear at the end. Results: <life>/test5_<task>.json.
"""
from __future__ import annotations

import argparse, copy, json, os, pickle, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu2 as M                                         # noqa: E402
from step1.external import cw_mu4 as M4                                        # noqa: E402
import cw_pilot as P                                                           # noqa: E402
from cw_run2 import PROTOCOLS                                                  # noqa: E402
from cw_life5 import live, wandb_init, wb_log, wb_save                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--life", default="results/cw_life5")
    ap.add_argument("--task", default="pushing")
    ap.add_argument("--mind", default="{}")
    ap.add_argument("--arms", default="emotion,fixed,z_mean,z_shuffle,memory_off,link_off")
    ap.add_argument("--protocols", default=",".join(PROTOCOLS))
    ap.add_argument("--final", type=int, default=100)
    ap.add_argument("--ep", type=int, default=250)
    ap.add_argument("--compile", default="default")
    ap.add_argument("--tag", default="", help="suffix of the results file, so arms can run as parallel processes")
    ap.add_argument("--zref_from", default="", help="a results file whose emotion arm gives the average feeling")
    ap.add_argument("--safe_kappa", type=float, default=1.0, help="the safe arm's confidence (OBS 5.149)")
    ap.add_argument("--seed_from", type=int, default=0, help="episodes j = seed_from .. seed_from + final - 1 (seeds "
                    "10,000 i + j): more episodes of a protocol, paired with every arm that ran the same j")
    ap.add_argument("--shift_p", type=float, default=0.0, help="chance per episode of a mid-episode shift of physics "
                    "(OBS 5.146: where the moment's feeling should matter); its draws are the same for every arm")
    ap.add_argument("--wandb", type=int, default=0, help="a W&B run of its own (opt-in: wb_stream.py streams results)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.backends.cuda.matmul.allow_tf32 = True
    m = M.load_model(os.path.join(a.life, "model.pt"), dev)
    ck = torch.load(os.path.join(a.life, "mind4.pt"), map_location=dev)
    affect = M4.load_affect(ck, dev)
    bsense = M4.BodySense().to(dev); bsense.load_state_dict(ck["bodysense"])
    doubt = M4.Doubt(affect.dh + 8).to(dev); doubt.load_state_dict(ck["doubt"])
    body_of = {"stacking2": "pushing", "pick_and_place": "picking"}.get(a.task, a.task)   # played as pushing / picking
    bp = M4.BodyParams(**ck.get("body_task", {}).get(body_of, ck["body"]))      # this task's own body
    mc = pickle.load(open(os.path.join(a.life, "memory_caregiver.pkl"), "rb"))
    MK = json.loads(a.mind)
    out_f = os.path.join(a.life, f"test5_{a.task}{a.tag}.json")
    res = json.load(open(out_f)) if os.path.exists(out_f) else {}
    if a.zref_from and "z_ref" not in res and os.path.exists(a.zref_from):
        res["z_ref"] = json.load(open(a.zref_from)).get("z_ref")
    pool = CWPool(a.final, {"task_generator_id": a.task}, P.WORLD,                # stacking2: seen as pushing, the
                  view=a.task if a.task in ("stacking2", "pick_and_place") else None)   # (OBS 5.143, 5.147)
    rng = np.random.default_rng(0); z_ref = res.get("z_ref"); zsum, zn = 0.0, 0
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    wb = wandb_init(a, f"cw_mu4_test_{os.path.basename(a.life.rstrip('/'))}_{a.task}{a.tag}", [], log)
    protocols = [p_ for p_ in a.protocols.split(",") if not (a.task == "stacking2" and p_ == "P3")]   # stacking2's
    for arm in a.arms.split(","):                                     # benchmark has no P3 (11 protocols)
        res.setdefault(arm, {})
        if arm == "z_mean" and z_ref is None:
            print("z_mean needs the emotion arm first (its average feeling)"); continue
        for i, pr in enumerate(protocols):
            if pr in res[arm]:
                continue
            t0 = time.time(); body = M4.Body(a.final, bp); body.standard()
            mind = M4.Mind4(m, dev, a.final, affect=affect, bodysense=bsense, memory=copy.deepcopy(mc["memory"]),
                            doubt=doubt, body_p=bp, fixed=arm in ("fixed", "fixed_deep"),
                            fixed_acts=[len(M4.THINK) - 1] + M4.DEFAULT_ACTS[1:] if arm == "fixed_deep" else None,
                            lam_body=ck.get("lam_body", 50.0), rule=arm == "rule",
                            safe=a.safe_kappa if arm == "safe" else None,
                            lesion=(None if arm in ("emotion", "fixed", "fixed_deep", "rule", "safe") else arm), z_ref=z_ref,
                            compile=a.compile or None, seed=1000 + i, explore=False, **MK)
            F, _, _, st = live(pool, a.task, mind, body, M4.LifeRecorder(a.final), None, rng, [pr] * a.final,
                               [10_000 * PROTOCOLS.index(pr) + j for j in range(a.seed_from, a.seed_from + a.final)],
                               a.ep, a.shift_p, log=log)
            if arm == "emotion" and getattr(mind, "z_n", 0):                    # the average feeling over every step
                zsum, zn = zsum + mind.z_sum.cpu().numpy(), zn + mind.z_n
                z_ref = (zsum / zn).tolist(); res["z_ref"] = z_ref
            res[arm][pr] = dict(last=[float(x) for x in F[:, -1]], think=st["think"], energy=float(body.e.mean()),
                                wear=float(body.w.mean()), deaths=st["deaths"])
            json.dump(res, open(out_f, "w"))
            wb_save(wb, [out_f])
            wb_log(wb, {f"{arm}/{pr}/last": float(F[:, -1].mean()), f"{arm}/{pr}/think": float(st["think"])})
            log(f"{a.task} {arm:10s} {pr:4s}: last fs {F[:, -1].mean():.3f} | think {st['think']:.2f} | energy "
                f"{body.e.mean():.2f} | {time.time() - t0:.0f}s")
        done = [p_ for p_ in protocols if p_ in res[arm]]
        if not done:
            continue
        log(f"{a.task} {arm}: mean last fs {np.mean([np.mean(res[arm][p_]['last']) for p_ in done]):.3f}, mean think "
            f"{np.mean([res[arm][p_]['think'] for p_ in done]):.2f}")
    pool.close()
    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    main()
