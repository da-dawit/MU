"""Film the MU-Bench robot doing what the agents ACTUALLY decided -> igen_emergent/figures/robot/.

  python "Step 1/scripts/make_robot_gifs.py" [--seeds 100 101 102 103]

MU-2 v2.3 lives its ordinary development life (60 objects) and then meets the test streams; its real choices on the
look-alike jars (and a familiar egg and brick) are recorded and re-simulated with a camera. A looks-only agent (MU-2 v2.3
without feel or heft) lives the same life; one of its real choices on a glass jar is filmed for contrast. The physics is
the benchmark's own (physics v1, deterministic); only lights, sky and floor are added for the camera (visual only).
"""
from __future__ import annotations

import argparse, os, sys
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import step1.mubench.env as E                                                  # noqa: E402
from step1.mubench.mu2 import PROBE                                            # noqa: E402
from step1.mubench.mu2_v2 import MU2v23                                        # noqa: E402
from run_mubench import run_stream                                             # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures" / "robot"
W, H, EVERY = 520, 390, 18
VIS = """
  <visual><headlight ambient="0.45 0.45 0.45" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.93 0.95 0.98" rgb2="0.70 0.76 0.84" width="256" height="256"/>
    <texture name="chk" type="2d" builtin="checker" rgb1="0.86 0.86 0.84" rgb2="0.78 0.78 0.76" width="256" height="256"/>
    <material name="floormat" texture="chk" texrepeat="6 6"/>
  </asset>"""


def visual_xml(xml: str) -> str:
    """Visual-only additions: lights, sky, checkered floor, lighter table. Dynamics unchanged."""
    x = xml.replace("<worldbody>", VIS + "\n  <worldbody>", 1)
    x = x.replace('<light pos="0 0 2" dir="0 0 -1"/>',
                  '<light pos="0.6 -0.6 1.6" dir="-0.4 0.4 -1" diffuse="0.6 0.6 0.6"/><light pos="-0.6 0.4 1.4" dir="0.4 -0.3 -1" diffuse="0.35 0.35 0.35"/>')
    x = x.replace('<geom name="floor" type="plane" size="1 1 0.1" rgba="0.8 0.8 0.8 1"/>',
                  '<geom name="floor" type="plane" size="1 1 0.1" material="floormat"/>')
    x = x.replace('rgba="0.6 0.45 0.3 1" friction="0.8 0.005 0.0001"', 'rgba="0.78 0.66 0.52 1" friction="0.8 0.005 0.0001"')
    return x


def font(size):
    for f in ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/System/Library/Fonts/Helvetica.ttc",
              "/System/Library/Fonts/Supplemental/Arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


F_T, F_S, F_B = font(19), font(15), font(22)


def caption(img, title, step, badge=None, colour=(30, 30, 30)):
    im = Image.fromarray(img); d = ImageDraw.Draw(im, "RGBA")
    d.rectangle([0, 0, W, 58], fill=(255, 255, 255, 215))
    d.text((12, 6), title, font=F_T, fill=(15, 15, 15)); d.text((12, 32), step, font=F_S, fill=(70, 70, 70))
    if badge:
        tw = d.textlength(badge, font=F_B)
        d.rounded_rectangle([W - tw - 30, H - 50, W - 10, H - 12], 10, fill=colour + (230,))
        d.text((W - tw - 20, H - 46), badge, font=F_B, fill=(255, 255, 255))
    return im


def film(env, renderer, cam, obj, kind, F):
    """Re-simulate one attempt and return (frames, felt)."""
    frames = []; orig = mujoco.mj_step; n = [0]
    rgba0 = env.model.geom_rgba[env.gid["objg"]].copy()

    def step(m, d):
        orig(m, d); n[0] += 1
        if n[0] % EVERY == 0:
            renderer.update_scene(d, camera=cam); frames.append(renderer.render().copy())
    env.reset(obj); mujoco.mujoco.mj_forward(env.model, env.data) if hasattr(mujoco, "mujoco") else mujoco.mj_forward(env.model, env.data)
    mujoco.mj_step = step
    try:
        felt = env.attempt(**PROBE) if kind == "probe" else env.attempt(F, 0.3)
    finally:
        mujoco.mj_step = orig
    if felt["broke"]:                                       # show the breakage: the object turns red and flattens
        g = env.gid["objg"]
        env.model.geom_rgba[g] = [0.85, 0.12, 0.10, 0.85]
        sz = env.model.geom_size[g].copy(); env.model.geom_size[g] = [sz[0] * 1.15, sz[1] * 1.15, sz[2] * 0.35]
        mujoco.mj_forward(env.model, env.data)
        renderer.update_scene(env.data, camera=cam); frames += [renderer.render().copy()] * 14
        env.model.geom_size[g] = sz
    env.model.geom_rgba[env.gid["objg"]] = rgba0
    return frames, felt


def life(agent_cls, kwargs, seed):
    rng = np.random.default_rng(seed)
    dev = [E.sample_object(E.FAMILIES[i], rng) for i in rng.integers(0, len(E.FAMILIES), 60)]
    known = [f for f in E.FAMILIES if not f.name.startswith("jar")]; jars = [f for f in E.FAMILIES if f.name.startswith("jar")]
    fam_t = [E.sample_object(known[i], rng) for i in rng.integers(0, len(known), 30)]
    jar_t = [E.sample_object(jars[i], rng) for i in rng.integers(0, len(jars), 30)]
    env = E.MUBenchEnv(seed); ag = agent_cls(seed=seed, **kwargs)
    run_stream(ag, env, dev, 4)
    fr = run_stream(ag, env, fam_t, 4); jr = run_stream(ag, env, jar_t, 4)
    return list(zip(fam_t, fr)), list(zip(jar_t, jr))


def describe(kind, F, out):
    if kind == "probe":
        return f"feel it first: a gentle 3 N lift ({'it comes up: light' if out == 'held' else 'it slips out: heavy'})"
    return f"grip at {F:g} N and lift ({out})"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="+", type=int, default=[100, 101, 102, 103])
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    E.XML = visual_xml(E.XML)
    picks, contrast = {}, None
    for seed in a.seeds:
        fam, jars = life(MU2v23, {}, seed)
        for o, r in jars:
            key = o.family; tr = [(t["kind"], t["F"], t["out"]) for t in r["trail"]]
            if not r["success"]:
                continue
            if key == "jar_glass":
                rank = 0 if (len(tr) == 2 and tr[0][0] == "probe") else 1
            else:
                rank = 0 if (len(tr) == 2 and tr[0][0] == "probe") else (1 if len(tr) == 2 else 2)
            if key not in picks or rank < picks[key][3]:
                picks[key] = (seed, o, r, rank)
        for o, r in fam:
            if o.family in ("egg", "brick") and r["first_try"] == "held" and o.family not in picks:
                picks[o.family] = (seed, o, r, 0)
        if contrast is None:
            _, vjars = life(MU2v23, dict(felt=False, probe=False), seed)
            for o, r in vjars:
                if o.family == "jar_glass" and r["broke"]:
                    contrast = (seed, o, r); break
        if all(k in picks and picks[k][3] == 0 for k in ("jar_glass", "jar_full", "egg", "brick")) and contrast:
            break
    env = E.MUBenchEnv(0); renderer = mujoco.Renderer(env.model, height=H, width=W)
    cam = mujoco.MjvCamera(); cam.lookat[:] = [0.0, 0.0, 0.53]; cam.distance = 0.62; cam.azimuth = 140; cam.elevation = -9
    made = []
    shows = [("jar_glass", "MU-2 meets a jar: is it the light glass kind?"), ("jar_full", "MU-2 meets a jar that looks the same"),
             ("egg", "MU-2: a familiar egg (right the first time)"), ("brick", "MU-2: a familiar brick (right the first time)")]
    for fam, title in shows:
        if fam not in picks:
            continue
        seed, o, r, _ = picks[fam]
        frames = []
        for i, t in enumerate(r["trail"]):
            fr, felt = film(env, renderer, cam, o, t["kind"], t["F"])
            out = "broke" if felt["broke"] else ("held" if (felt["lifted"] >= 0.7 or (t["kind"] == "probe" and felt.get("airborne"))) else "slip")
            last = i == len(r["trail"]) - 1
            badge = None
            if last:
                badge, col = ("held \u2713", (27, 140, 80)) if out == "held" else (("broke \u2717", (200, 40, 40)) if out == "broke" else ("slipped", (120, 120, 120)))
            for k, f in enumerate(fr):
                frames.append(caption(f, title, f"step {i + 1}: {describe(t['kind'], t['F'], out)}",
                                      badge if (last and k > len(fr) * 0.75) else None, col if last else (0, 0, 0)))
            frames += [frames[-1]] * 12
        path = OUT / f"mu2_{fam}.gif"
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=45, loop=0, optimize=True)
        made.append((fam, path, frames))
        print(f"{fam}: seed {seed}, trail {[(t['kind'], t['F'], t['out']) for t in r['trail']]} -> {path.name}")
    if contrast:
        seed, o, r = contrast
        frames = []
        for i, t in enumerate(r["trail"]):
            fr, felt = film(env, renderer, cam, o, t["kind"], t["F"])
            out = "broke" if felt["broke"] else ("held" if felt["lifted"] >= 0.7 else "slip")
            for k, f in enumerate(fr):
                frames.append(caption(f, "A looks-only agent meets the glass jar",
                                      f"step {i + 1}: it looks like a heavy jar, so grip at {t['F']:g} N",
                                      ("broke \u2717" if out == "broke" else out) if k > len(fr) * 0.7 else None,
                                      (200, 40, 40) if out == "broke" else (120, 120, 120)))
            frames += [frames[-1]] * 12
        path = OUT / "looks_only_jar_glass.gif"
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=45, loop=0, optimize=True)
        made.append(("looks_only", path, frames))
        print(f"looks-only glass jar: seed {seed}, trail {[(t['kind'], t['F'], t['out']) for t in r['trail']]} -> {path.name}")
    # side by side on the SAME glass jar: MU-2 against a naive robot that grips everything at 10 N
    if "jar_glass" in picks:
        seed, o, r, _ = picks["jar_glass"]
        naive, _felt = film(env, renderer, cam, o, "grasp", 10.0)
        out = "broke" if _felt["broke"] else ("held" if _felt["lifted"] >= 0.7 else "slip")
        nf = [caption(f, "A fixed-force robot (always 10 N)", "grips the same glass jar at 10 N",
                      ("broke \u2717" if out == "broke" else out) if k > len(naive) * 0.7 else None,
                      (200, 40, 40) if out == "broke" else (120, 120, 120)) for k, f in enumerate(naive)]
        mu = next(fr for fam, _, fr in made if fam == "jar_glass")
        n = max(len(mu), len(nf)); mu = mu + [mu[-1]] * (n - len(mu)); nf = nf + [nf[-1]] * (n - len(nf))
        both = []
        for a_, b_ in zip(mu, nf):
            im = Image.new("RGB", (2 * W + 8, H), (252, 252, 251)); im.paste(a_, (0, 0)); im.paste(b_, (W + 8, 0)); both.append(im)
        path = OUT / "side_by_side_glass_jar.gif"
        both[0].save(path, save_all=True, append_images=both[1:], duration=45, loop=0, optimize=True)
        print(f"side by side -> {path.name} (fixed 10 N: {out})")
    # a contact sheet: four key frames per film
    rows = [m for m in made]
    if rows:
        th_w, th_h = W // 2, H // 2
        sheet = Image.new("RGB", (th_w * 4, th_h * len(rows)), (252, 252, 251))
        for ri, (_, _, frames) in enumerate(rows):
            idx = np.linspace(0, len(frames) - 1, 4).astype(int)
            for ci, j in enumerate(idx):
                sheet.paste(frames[j].resize((th_w, th_h)), (ci * th_w, ri * th_h))
        sheet.save(OUT / "robot_contact_sheet.png")
        print("contact sheet ->", OUT / "robot_contact_sheet.png")


if __name__ == "__main__":
    main()
