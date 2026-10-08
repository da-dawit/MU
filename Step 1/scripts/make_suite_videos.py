"""Rollout videos of the MU-Bench suite: what the agents ACTUALLY did, re-simulated with a camera -> figures/robot_suite/

  python "Step 1/scripts/make_suite_videos.py" [--root "Step 1/results/suite5_remote/suite5"] [--rl varibad]

For each task (grasp, push, twist, press, drawer) the final unseen-seed run (OBS 5.68) is searched for a LOOK-ALIKE object
on which the final MU-2 (no training) and a trained deep-RL agent did different things. The test objects are rebuilt
exactly from the seed (the same generator as run_mubench.py, so hidden properties the logs do not store — stiffness,
drag — are exact), and each agent's recorded actions (gentle probe, then grips / pushes / twists / presses / pulls at its
chosen levels) are re-simulated with a camera. Physics is the benchmark's own (deterministic); only lights, sky and
floor are added for the camera. Output per task: a side-by-side GIF and MP4.
"""
from __future__ import annotations

import argparse, glob, importlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from step1.mubench.env import sample_object                                     # noqa: E402
from step1.mubench.tasks import get_task                                        # noqa: E402
from step1.mubench.mu2 import PROBE                                             # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures" / "robot_suite"
W, H = 480, 360
VIS = """
  <visual><headlight ambient="0.45 0.45 0.45" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.93 0.95 0.98" rgb2="0.70 0.76 0.84" width="256" height="256"/>
    <texture name="chk" type="2d" builtin="checker" rgb1="0.86 0.86 0.84" rgb2="0.78 0.78 0.76" width="256" height="256"/>
    <material name="floormat" texture="chk" texrepeat="6 6"/>
  </asset>"""
# camera per task: lookat, distance, azimuth, elevation; frames every n physics steps
CAM = {"grasp": ((0.0, 0.0, 0.47), 0.62, 135, -18, 18), "push": ((0.12, 0.0, 0.42), 0.75, 125, -28, 6),
       "twist": ((0.0, 0.0, 0.50), 0.32, 120, -38, 2), "press": ((0.0, 0.0, 0.45), 0.36, 125, -30, 6),
       "drawer": ((0.0, 0.0, 0.48), 0.70, 215, -22, 1)}
VERB = {"grasp": ("grips", "HELD", "CRUSHED"), "push": ("pushes", "IN THE ZONE", "FELL OFF"),
        "twist": ("twists", "OPENED", "CRACKED"), "press": ("presses", "CLICKED", "BROKE"),
        "drawer": ("pulls", "OPENED", "HANDLE SNAPPED")}
NAMES = {"mu2e5": "MU-2 (no training)", "varibad": "VariBAD (trained, 3,000)", "ppo": "PPO (trained, 3,000)",
         "rl2": "RL² (trained, 3,000)", "td3": "TD3 (trained, 3,000)"}


def font(size):
    for f in ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/System/Library/Fonts/Helvetica.ttc",
              "/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


F_T, F_S, F_B = font(18), font(14), font(20)


def caption(img, title, step, badge=None, colour=(30, 30, 30)):
    im = Image.fromarray(img); d = ImageDraw.Draw(im, "RGBA")
    d.rectangle([0, 0, W, 52], fill=(255, 255, 255, 220))
    d.text((10, 5), title, font=F_T, fill=(15, 15, 15)); d.text((10, 30), step, font=F_S, fill=(70, 70, 70))
    if badge:
        tw = d.textlength(badge, font=F_B)
        d.rounded_rectangle([W - tw - 28, H - 46, W - 8, H - 10], 9, fill=colour + (230,))
        d.text((W - tw - 18, H - 42), badge, font=F_B, fill=(255, 255, 255))
    return im


def make_env(task, seed):
    """The task's environment with visual-only additions (lights, sky, checkered floor)."""
    t = get_task(task, "v2")
    if task == "grasp":
        import step1.mubench.env as mod
    else:
        mod = importlib.import_module(f"step1.mubench.tasks.{task}")
    xml0 = mod.XML
    x = xml0.replace("<worldbody>", VIS + "\n  <worldbody>", 1)
    x = x.replace('rgba="0.8 0.8 0.8 1"', 'material="floormat"', 1)
    mod.XML = x
    try:
        env = t.env(seed)
    finally:
        mod.XML = xml0
    return t, env


def streams(task, seed, dev=60, test=30, change=40):
    """The exact test objects of run_mubench.py for this seed (same generator, same order)."""
    t = get_task(task, "v2"); FAM, NOV, LOOK = t.families, t.novel, tuple(t.lookalike)
    known = [f for f in FAM if f.name not in LOOK]; jars = [f for f in FAM if f.name in LOOK]
    rng = np.random.default_rng(seed)
    [sample_object(FAM[i], rng) for i in rng.integers(0, len(FAM), dev)]
    tests = {"familiar": [sample_object(known[i], rng) for i in rng.integers(0, len(known), test)],
             "lookalike_jars": [sample_object(jars[i], rng) for i in rng.integers(0, len(jars), test)],
             "novel": [sample_object(NOV[i], rng) for i in rng.integers(0, len(NOV), test)]}
    crng = np.random.default_rng(30_000 + seed)
    tests["changed"] = [t.change(sample_object(known[i], crng)) for i in crng.integers(0, len(known), change)]
    return tests


def film(task, env, renderer, cam, obj, kind, F, every):
    """Re-simulate one action and return (frames, felt)."""
    frames = []; orig = mujoco.mj_step; n = [0]

    def step(m, d, nstep=1):
        for _ in range(nstep):
            orig(m, d); n[0] += 1
            if n[0] % every == 0:
                renderer.update_scene(d, camera=cam); frames.append(renderer.render().copy())
    env.reset(obj)
    renderer.update_scene(env.data, camera=cam); frames.append(renderer.render().copy())
    mujoco.mj_step = step
    try:
        felt = (env.probe(**PROBE) if hasattr(env, "probe") else env.attempt(**PROBE)) if kind == "probe" else env.attempt(F, 0.3)
    finally:
        mujoco.mj_step = orig
    renderer.update_scene(env.data, camera=cam); frames += [renderer.render().copy()] * 10    # hold the end state
    return frames, felt


def episode(task, env, renderer, cam, obj, trail, who, every):
    """All recorded actions of one agent on one object, captioned."""
    verb, ok_word, bad_word = VERB[task]
    out_frames = []
    acts = [(t["kind"], t["F"]) for t in trail if t["kind"] in ("probe", "grasp")]
    for k, (kind, F) in enumerate(acts):
        fr, felt = film(task, env, renderer, cam, obj, kind, F, every)
        if kind == "probe":
            step = f"step {k + 1}: feels it first (a gentle test at level 3)"
            badge, col = ("feels: " + ("gives at once" if felt["airborne"] else "resists")), (60, 110, 200)
        else:
            step = f"step {k + 1}: {verb} at level {F:g}"
            if felt["broke"]:
                badge, col = bad_word, (200, 40, 40)
            elif felt["lifted"] >= 0.7:
                badge, col = ok_word, (30, 150, 90)
            else:
                badge, col = "not enough", (150, 120, 40)
        title = f"{NAMES.get(who, who)} — {obj.family.replace('_', ' ')}"
        out_frames += [caption(f, title, step) for f in fr[:-10]] + [caption(f, title, step, badge, col) for f in fr[-10:]]
        if felt["broke"]:
            break
    return out_frames


def side_by_side(a, b):
    n = max(len(a), len(b)); a = a + [a[-1]] * (n - len(a)); b = b + [b[-1]] * (n - len(b))
    out = []
    for x, y in zip(a, b):
        im = Image.new("RGB", (2 * W + 8, H), (250, 250, 248)); im.paste(x, (0, 0)); im.paste(y, (W + 8, 0)); out.append(im)
    return out


def save(frames, path):
    frames[0].save(str(path) + ".gif", save_all=True, append_images=frames[1:], duration=50, loop=0, optimize=True)
    tmp = Path(str(path) + "_frames"); tmp.mkdir(exist_ok=True)
    for i, f in enumerate(frames):
        f.save(tmp / f"{i:05d}.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "20", "-i", str(tmp / "%05d.png"), "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(path) + ".mp4"], check=False)
    for p in tmp.glob("*.png"):
        p.unlink()
    tmp.rmdir()


def pick(task, root, rl):
    """A look-alike object of an unseen seed where MU-2 succeeded and the RL agent broke it (else: did worse)."""
    best = None
    for f in sorted(glob.glob(f"{root}/{task}/mubench/mubench_mu2e5_seeds*.json")):
        seed = int(f.split("seeds")[-1].split(".")[0])
        mu = json.load(open(f))["mu2e5"][0]
        g = glob.glob(f"{root}/{task}/mubench/mubench_{rl}_seeds{seed}.json")
        if not g:
            continue
        r = json.load(open(g[0]))[rl][0]
        for stream in ("lookalike_jars", "changed"):
            for i, (a, b) in enumerate(zip(mu[stream + "_rows"], r[stream + "_rows"])):
                score = (a["success"] and not a["broke"]) * 2 + b["broke"] * 3 + (a["first_try"] == "held")
                if a["success"] and (b["broke"] or not b["success"] or b["attempts"] > a["attempts"]):
                    if best is None or score > best[0]:
                        best = (score, seed, stream, i, a["trail"], b["trail"])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "Step 1/results/suite5_remote/suite5"))
    ap.add_argument("--rl", default="varibad")
    ap.add_argument("--tasks", nargs="+", default=["grasp", "push", "twist", "press", "drawer"])
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    for task in a.tasks:
        got = pick(task, a.root, a.rl)
        if got is None:
            print(task, ": no contrasting episode found"); continue
        _, seed, stream, i, tr_mu, tr_rl = got
        obj = streams(task, seed)[stream][i]
        t, env = make_env(task, seed)
        renderer = mujoco.Renderer(env.model, height=H, width=W)
        look, dist, az, el, every = CAM[task]
        cam = mujoco.MjvCamera(); cam.lookat[:] = look; cam.distance, cam.azimuth, cam.elevation = dist, az, el
        A = episode(task, env, renderer, cam, obj, tr_mu, "mu2e5", every)
        B = episode(task, env, renderer, cam, obj, tr_rl, a.rl, every)
        save(side_by_side(A, B), OUT / f"{task}_mu2_vs_{a.rl}")
        print(f"{task}: seed {seed} {stream} #{i} {obj.family}: MU-2 {[(x['kind'], x['F'], x['out']) for x in tr_mu if x['kind'] in ('probe', 'grasp')]} | "
              f"{a.rl} {[(x['kind'], x['F'], x['out']) for x in tr_rl if x['kind'] in ('probe', 'grasp')]} -> {OUT / (task + '_mu2_vs_' + a.rl)}.gif/.mp4")
        renderer.close()


if __name__ == "__main__":
    main()
