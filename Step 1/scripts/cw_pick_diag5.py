"""Can MU v4 keep a lift it is handed, and does it choose to? (OBS 5.128)

  PYTHONPATH=. /venv/main/bin/python scripts/cw_pick_diag5.py --life results/cw_life5_g0 --mind '{...}' [--n 64]

CausalWorld's grasp program (the caregiver's hand) grasps and lifts. Three steps into its lift (its phase 2), MU v4
takes over with the episode's own goal in the air, the standard body, and no one there. The same picking worlds
(P10d, seeds 980,000+) for every arm:
  reflex      the program keeps going: what holding on can achieve
  free        MU's emotion chooses its mental acts, as at test
  fixed       MU v2.4's default acts (no hold)
  hold        the hold act forced on (grip set-point at least 8 mm): can a persistent grip intention keep the cube?
  hold_deep   hold, and the deepest imagination: does thinking more keep it?
  hold_nobody hold, with imagination not valued by the body (lam_body 0): does the effort a squeeze costs in
              imagination talk MU out of gripping?
  hold_strong hold, with fingertip commands up to 4 cm a step (not 2): under position control the command is the
              force, and CausalWorld's program lifts with a median 3.6 cm command (OBS 5.112, 5.134)
  hold_unit   hold, with the fingers moving together (per-finger moves at 0.1 of their spread): a hand, not three
              fingers, carries the cube
  hold_strong_unit   both
  hold_face   hold, each fingertip aimed at the centre of its nearest side face and squeezing along that face's
              normal, not toward the cube's axis (OBS 5.143)
  free_face   emotion's own choices, with that grip
  hold_slip   hold, with the slip reflex: the grip tightens 2 mm a step while the held cube sinks against the
              fingertips, up to 12 mm (grip-load coupling, Johansson & Westling 1984; OBS 5.147)
  free_slip   emotion's own choices, with the slip reflex
Per arm, over the robots handed over: the cube's highest and final height, the goal's height, kept (the cube still 2
cm up at the end, or at the goal), final fractional success; for MU, how often its own choice was to hold, and its
plans' grip and rise just after the handover.
Reading: hold keeps the cube and free does not -> MU can hold but does not choose to (the fix is in emotion's choice).
Hold loses it too -> the motor plan itself loses the cube; then hold_deep and hold_nobody say whether more imagination
or an imagination not weighed by the body's effort keeps it.
"""
from __future__ import annotations

import argparse, copy, json, os, pickle, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu2 as M                                         # noqa: E402
from step1.external import cw_mu4 as M4                                       # noqa: E402
from step1.external.cw_mu import CPOS, CSIZE, GPOS, TIP                        # noqa: E402
import cw_pilot as P                                                           # noqa: E402
from cw_life5 import mem_key                                                   # noqa: E402

ARMS = ("reflex", "free", "fixed", "hold", "hold_deep", "hold_nobody", "hold_strong", "hold_unit", "hold_strong_unit",
        "hold_face", "free_face", "hold_slip", "free_slip")
ARM_KW = {"hold_strong": {"step_max": 0.04}, "hold_unit": {"finger_scale": 0.1},
          "hold_strong_unit": {"step_max": 0.04, "finger_scale": 0.1},
          "hold_face": {"synergy": "grip_face"}, "free_face": {"synergy": "grip_face"},   # OBS 5.143
          "hold_slip": {"slip_reflex": True}, "free_slip": {"slip_reflex": True}}        # OBS 5.147


def force(mind, hold, deep):
    """Override MU's own choice of the hold act (and of depth) at every decision."""
    dec = mind._decide

    def d(*x):
        dec(*x)
        if hold:
            mind.acts[:, 3] = 1
        if deep:
            mind.acts[:, 0] = len(M4.THINK) - 1
    mind._decide = d


def handover(pool, arm, names, seeds, mind, body, ep, after=3):
    """One episode per world: the program grasps and lifts; `after` steps into its lift, MU's hand (or, for the reflex
    arm, still the program's). Returns per-robot measurements after the handover."""
    n = len(pool); O = pool.protocol("picking", names, seeds)
    pool.call_all("scripted", ["reset"] * n)
    since = np.full(n, -1); mine = np.zeros(n, bool); touching = np.zeros(n, bool); I = None
    zmax = np.zeros(n); grip, rise, chose_hold = [], [], []
    for t in range(ep):
        prog = ~mine | (arm == "reflex")
        out = pool.call_all("scripted", ["act" if p_ else None for p_ in prog])
        Am = mind.act(O, body.state(), body.age, touching) if mind is not None else O[:, TIP].copy()
        for i in np.nonzero(prog)[0]:
            if out[i] is not None:
                Am[i] = np.asarray(out[i][0], np.float32)
                if out[i][1] == 2 and since[i] < 0:
                    since[i] = t
        new = (since >= 0) & (t - since >= after) & ~mine
        mine |= new
        if mind is not None:
            mind.guided_now = ~mine                       # a hold by the program's hand teaches memory no grip
            took = mine & (t - since <= after + 3)        # MU's first plans after taking over
            if took.any():
                grip.extend(mind.last_p[torch.as_tensor(np.nonzero(took)[0])][:, 4].cpu().tolist())
                rise.extend(mind.last_p[torch.as_tensor(np.nonzero(took)[0])][:, 2].cpu().tolist())
            if mind.decided[0] and mine.any():
                chose_hold.extend((mind.acts[mine, 3] == 1).tolist())
        Ax = body.execute(O, Am)
        O2, _, _, I, sense = pool.step(Ax, sense=True)
        fs = np.array([i_["fractional_success"] for i_ in I], np.float32)
        felt = body.step(O, Ax, O2, sense, fs, mind.think if mind is not None else np.zeros(n, np.float32))
        if mind is not None:
            mind.observe(O, Ax, O2, felt=felt, sense=sense, mem_key=mem_key(mind, O2))
        touching = (sense["tip_force_cube"] > 0.2).sum(1) >= 2
        bottom = O2[:, CPOS][:, 2] - O2[:, CSIZE][:, 0] / 2
        zmax = np.where(mine, np.maximum(zmax, bottom), zmax)
        O = O2
    bottom = O[:, CPOS][:, 2] - O[:, CSIZE][:, 0] / 2
    goal_b = O[:, GPOS][:, 2] - O[:, CSIZE][:, 0] / 2
    at_goal = np.linalg.norm(O[:, CPOS] - O[:, GPOS], axis=1) < O[:, CSIZE][:, 0] / 2
    fs = np.array([i_["fractional_success"] for i_ in I], np.float32)
    k = mine
    res = dict(handed_over=int(k.sum()))
    if k.any():
        res.update(max_height_cm=float(zmax[k].mean() * 100), final_height_cm=float(bottom[k].mean() * 100),
                   goal_height_cm=float(goal_b[k].mean() * 100),
                   kept=float(((bottom[k] > 0.02) | at_goal[k]).mean()), fs=float(fs[k].mean()))
    if grip:
        res.update(grip_mm_after=float(np.mean(grip) * 1000), rise_mm_after=float(np.mean(rise) * 1000))
    if chose_hold:
        res.update(chose_hold=float(np.mean(chose_hold)))
    if mind is not None and getattr(mind, "slip_reflex", False):
        res.update(slips=int(mind.slips), grip_extra_mm_end=float(mind.grip_extra[k].mean() * 1000) if k.any() else 0.0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--life", default="results/cw_life5_g0")
    ap.add_argument("--mind", default="{}")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--ep", type=int, default=250)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--compile", default="default")
    ap.add_argument("--out", default="")
    ap.add_argument("--protocol", default="P10d", help="the picking worlds (P10d: space A's every intervention; P0: default)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.backends.cuda.matmul.allow_tf32 = True
    m = M.load_model(os.path.join(a.life, "model.pt"), dev)
    ck = torch.load(os.path.join(a.life, "mind4.pt"), map_location=dev)
    affect = M4.load_affect(ck, dev)
    bsense = M4.BodySense().to(dev); bsense.load_state_dict(ck["bodysense"])
    doubt = M4.Doubt(affect.dh + 8).to(dev); doubt.load_state_dict(ck["doubt"])
    bp = M4.BodyParams(**ck.get("body_task", {}).get("picking", ck["body"]))
    mc = pickle.load(open(os.path.join(a.life, "memory_caregiver.pkl"), "rb"))
    names, seeds = [a.protocol] * a.n, list(range(980_000, 980_000 + a.n))
    pool = CWPool(a.n, {"task_generator_id": "picking"}, P.WORLD); res = {}
    for arm in a.arms.split(","):
        body = M4.Body(a.n, bp); body.standard()
        mind = None
        if arm != "reflex":
            mind = M4.Mind4(m, dev, a.n, affect=affect, bodysense=bsense, memory=copy.deepcopy(mc["memory"]),
                            doubt=doubt, body_p=bp, fixed=(arm == "fixed"),
                            lam_body=0.0 if arm == "hold_nobody" else ck.get("lam_body", 50.0),
                            compile=a.compile or None, seed=7, explore=False,
                            **{**json.loads(a.mind), **ARM_KW.get(arm, {})})
            force(mind, hold=arm.startswith("hold"), deep=arm == "hold_deep")
        res[arm] = handover(pool, arm, names, seeds, mind, body, a.ep)
        print(arm, json.dumps(res[arm]), flush=True)
    pool.close()
    out = a.out or os.path.join(a.life, "pick_diag5.json")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
