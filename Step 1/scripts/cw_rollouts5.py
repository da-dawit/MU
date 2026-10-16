"""Rollout GIFs of MU v4 (ADR-E53) on CausalWorld's own protocols: the fixed default acts (left) and emotion (right),
side by side, on the same world.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_rollouts5.py --life results/cw_life5_g0 --task pushing --mind '{...}' \\
      [--protocols P0,P6,P11] [--pick first|gap] [--safe_kappa 2] [--out <life>/rollouts]

Each protocol shows one of its test worlds (seed 10,000 i + j, as scored): j = 0 (--pick first, unselected), or the
episode where the two arms' scored final success differed most (--pick gap, said in the caption). The episode is run by
cw_life5.live itself, exactly as in the tests: the standard body, no one there, no shifts. Imagination is sampled, so a
rerun of the same world can end differently from the scored episode; both are printed.
Each frame: CausalWorld's fractional success and the body's energy; for emotion, also how deeply it is thinking (x the
default), the drive it forecasts 50 steps ahead (how it expects to feel), and its acts (cautious or curious, hold, call).
--safe_kappa: emotion leaves the default acts only on sure evidence (OBS 5.151: kappa 2, +0.046 over fixed in pushing).
stacking2 and pick_and_place are played as in the tests (cw_test5): seen as pushing (one chosen block) and as picking
(the wall unseen), with that task's body.
"""
from __future__ import annotations

import argparse, copy, glob, json, os, pickle, sys
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu2 as M                                         # noqa: E402
from step1.external import cw_mu4 as M4                                       # noqa: E402
import cw_pilot as P                                                           # noqa: E402
from cw_run2 import PROTOCOLS                                                  # noqa: E402
from cw_life5 import live                                                      # noqa: E402
from cw_rollouts import frames_of, grid, save_gif, W, H                        # noqa: E402

THINK_X = [n * i / (M4.THINK[1][0] * M4.THINK[1][1]) for n, i, _ in M4.THINK]   # each tier's imagination x the default
RISK_WORD = {0: "curious", 1: "", 2: "cautious"}


def panel(img, title, fs, energy, emo=None, scored=None):
    """One camera frame with its captions: the title and success on top, the body (and emotion) along the bottom."""
    im = Image.fromarray(img); d = ImageDraw.Draw(im, "RGBA"); f = ImageFont.load_default()
    d.rectangle([0, 0, W, 30], fill=(255, 255, 255, 215)); d.text((6, 4), title, fill=(10, 10, 10), font=f)
    col = (30, 150, 90) if fs > 0.9 else (150, 120, 40) if fs > 0.3 else (90, 90, 90)
    d.text((6, 17), f"fractional success {fs:.2f}" + ("  SOLVED" if fs > 0.9 else "") +
           (f"  (scored {scored:.2f})" if scored is not None else ""), fill=col, font=f)
    top = H - (30 if emo else 16)
    d.rectangle([0, top, W, H], fill=(255, 255, 255, 215))
    d.text((6, top + 2), "energy", fill=(10, 10, 10), font=f)
    d.rectangle([52, top + 4, 152, top + 11], outline=(90, 90, 90))
    d.rectangle([52, top + 4, 52 + int(100 * float(np.clip(energy, 0, 1))), top + 11],
                fill=(60, 140, 200) if energy > 0.3 else (210, 80, 60))
    if emo:
        d.text((160, top + 2), f"thinking x{emo['think']:.2f}", fill=(10, 10, 10), font=f)
        d.text((6, top + 16), f"feels: drive {emo['mood']:.3f} ahead  {emo['acts']}", fill=(60, 40, 120), font=f)
    return im


def capture(pool, arm, per, protos, picks, affect, every, ep, label="MU v4 emotion"):
    """The per-step hook for cw_life5.live: a captioned frame of every world, every `every` steps and the last."""
    acts0 = None

    def on_step(t, fs, mi, bd):
        nonlocal acts0
        if t % every and t != ep - 1:
            return
        emo = mood = None
        if arm == "emotion":
            if acts0 is None:
                acts0 = torch.as_tensor(np.tile(M4.DEFAULT_ACTS, (len(protos), 1)), device=mi.zv.device)
            with torch.no_grad():                          # how it expects to feel: its own forecast of drive, 50 ahead
                mood = affect.predict(mi.zv, acts0, c=mi.context()).mean(0)[:, M4.HORIZONS.index(50)].cpu().numpy()
        for k, fr in enumerate(frames_of(pool)):
            if arm == "emotion":
                ac = mi.acts[k]
                words = [w for w in (RISK_WORD[int(ac[1])], "hold" if ac[3] else "", "call" if ac[4] else "") if w]
                emo = dict(think=THINK_X[int(ac[0])], mood=float(mood[k]), acts=" ".join(words))
            j, se, sf = picks[protos[k]]
            title = f"{label if arm == 'emotion' else 'fixed acts'}: {protos[k]} world {j}, t {t * 0.04:.1f}s"
            per[k].append(panel(fr, title, float(fs[k]), float(bd.e[k]), emo, se if arm == "emotion" else sf))
    return on_step


def pick_episodes(life, task, protocols, how):
    """Which test world of each protocol to show (j = 0, or where emotion and fixed scored most differently), with both
    arms' scored final success there when the test results are at hand."""
    arms = {}
    for fn in glob.glob(os.path.join(life, f"test5_{task}*.json")):
        for k, v in json.load(open(fn)).items():
            if isinstance(v, dict):
                arms.setdefault(k, {}).update(v)
    out = {}
    for p in protocols:
        have = p in arms.get("emotion", {}) and p in arms.get("fixed", {})
        if not have:
            out[p] = (0, None, None); continue
        e, fx = np.asarray(arms["emotion"][p]["last"]), np.asarray(arms["fixed"][p]["last"])
        n = min(len(e), len(fx)); j = int(np.argmax(np.abs(e[:n] - fx[:n]))) if how == "gap" else 0
        out[p] = (j, float(e[j]), float(fx[j]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--life", default="results/cw_life5_g0")
    ap.add_argument("--task", default="pushing")
    ap.add_argument("--mind", default="{}")
    ap.add_argument("--protocols", default="P0,P6,P11")
    ap.add_argument("--pick", default="first", choices=["first", "gap"])
    ap.add_argument("--ep", type=int, default=250)
    ap.add_argument("--every", type=int, default=2, help="a frame every this many control steps")
    ap.add_argument("--out", default="")
    ap.add_argument("--compile", default="default")
    ap.add_argument("--safe_kappa", type=float, default=0.0, help="> 0: the emotion arm is safe improvement (cw_test5)")
    a = ap.parse_args()
    out = a.out or os.path.join(a.life, "rollouts"); os.makedirs(out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.backends.cuda.matmul.allow_tf32 = True
    m = M.load_model(os.path.join(a.life, "model.pt"), dev)
    ck = torch.load(os.path.join(a.life, "mind4.pt"), map_location=dev)
    affect = M4.load_affect(ck, dev)
    bsense = M4.BodySense().to(dev); bsense.load_state_dict(ck["bodysense"])
    doubt = M4.Doubt(affect.dh + 8).to(dev); doubt.load_state_dict(ck["doubt"])
    body_of = {"stacking2": "pushing", "pick_and_place": "picking"}.get(a.task, a.task)   # as in cw_test5
    bp = M4.BodyParams(**ck.get("body_task", {}).get(body_of, ck["body"]))
    mc = pickle.load(open(os.path.join(a.life, "memory_caregiver.pkl"), "rb"))
    protos = a.protocols.split(","); picks = pick_episodes(a.life, a.task, protos, a.pick)
    names = protos; seeds = [10_000 * PROTOCOLS.index(p) + picks[p][0] for p in protos]
    pool = CWPool(len(protos), {"task_generator_id": a.task}, P.WORLD,
                  view=a.task if a.task in ("stacking2", "pick_and_place") else None)
    label = f"MU emotion (safe k{a.safe_kappa:g})" if a.safe_kappa > 0 else "MU v4 emotion"
    frames, final = {}, {}
    for arm in ("fixed", "emotion"):
        per = [[] for _ in protos]
        body = M4.Body(len(protos), bp); body.standard()
        mind = M4.Mind4(m, dev, len(protos), affect=affect, bodysense=bsense, memory=copy.deepcopy(mc["memory"]),
                        doubt=doubt, body_p=bp, fixed=(arm == "fixed"), lam_body=ck.get("lam_body", 50.0),
                        safe=a.safe_kappa if (arm == "emotion" and a.safe_kappa > 0) else None,
                        compile=a.compile or None, seed=1000, explore=False, **json.loads(a.mind))

        on_step = capture(pool, arm, per, protos, picks, affect, a.every, a.ep, label)
        F, _, _, st = live(pool, a.task, mind, body, M4.LifeRecorder(len(protos)), None, np.random.default_rng(0),
                           names, seeds, a.ep, 0.0, log=lambda *x: None, on_step=on_step)
        frames[arm], final[arm] = per, F[:, -1]
    for k, p in enumerate(protos):
        save_gif(grid([frames["fixed"][k], frames["emotion"][k]], cols=2),
                 os.path.join(out, f"{a.task}_{p}_{a.pick}_fixed_vs_emotion.gif"))
    save_gif(grid(frames["emotion"], cols=min(3, len(protos))), os.path.join(out, f"{a.task}_{a.pick}_emotion_grid.gif"))
    print(json.dumps({"task": a.task, "pick": a.pick, "worlds": {p: picks[p][0] for p in protos},
                      "final": {arm: {p: round(float(v), 3) for p, v in zip(protos, final[arm])} for arm in final},
                      "scored": {p: {"emotion": picks[p][1], "fixed": picks[p][2]} for p in protos}}), flush=True)
    pool.close()


if __name__ == "__main__":
    main()
