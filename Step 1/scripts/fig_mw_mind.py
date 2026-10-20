"""Figures of MU's whole mind on Meta-World (mw_mind): GIFs of its thought experiments and of its first episodes.
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/fig_mw_mind.py [out_dir]     # default ../figures/metaworld

  mu_thought_experiments.gif  MU's thought experiments in two scenes (a drawer, a lever): ten imagined pushes and a lift
                              each, the scene restored after every one, and what MU concludes
  mu_ml10_transfer.gif        ML10's five test tasks, never played: the first episode of each, by a mind that played only
                              in ML10's training scenes (each task from that mind as play left it)
  mu_mt10.gif                 MT10's ten tasks: the first episode of each after reward-free play in one scene of each
  mu_goals_from_feel.gif      the goal hidden (meta-test protocol): MU feels its way in its adaptation episodes, its
                              belief a red cross, then goes where it believes without reward (the green dot is the true
                              goal, shown to the reader, never to MU)
Each GIF comes with a PNG of its last frame. Same protocol as scripts/check_mw_mind.py: here the thought experiments
run in a copy of the simulator (on the box, in MU's learned models); goals are visible; success is Meta-World's own.
"""
from __future__ import annotations

import copy, os, sys, warnings

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import metaworld.env_dict as ED                                                  # noqa: E402
from step1.external import mw_mind as MM                                         # noqa: E402
from step1.external.mw_pool import MWPool                                        # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                                         "figures", "metaworld")
CAM, PANEL, EVERY, MS = "corner4", 240, 3, 60
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"; BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def font(size, bold=False):
    try:
        return ImageFont.truetype(BOLD if bold else FONT, size)
    except OSError:
        return ImageFont.load_default()


F_T, F_S = font(15, True), font(12)


def short(task):
    return task.replace("-v3", "")


def saw(g):
    """What the thought experiments found, in a few words."""
    if g.has("constrained", 0):
        ax = np.round(np.abs(np.asarray(g.axis[0])), 2); name = "xyz"[int(np.argmax(ax))]
        return f"moves only along {name}; " + ("lifts" if g.has("liftable", 0) else "won't lift")
    if g.has("free", 0):
        return "moves freely; " + ("lifts" if g.has("liftable", 0) else "won't lift")
    return "fixed"


def story(src):
    """A story's source, in words: 'drawer-close play' or 'shelf-place, episode 1'."""
    task, _, rest = src.partition(" world ")
    return f"{short(task)} play" if "(play)" in rest else f"{short(task)}, episode {int(rest.split()[0]) + 1}"


def caption(img, top, lines, ok=None):
    """A frame with a title band on top and caption lines below; ok: True green, False red."""
    im = Image.fromarray(img).convert("RGBA"); W, H = im.size
    band = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(band)
    d.rectangle([0, 0, W, 22], fill=(0, 0, 0, 150)); d.rectangle([0, H - 16 * len(lines) - 6, W, H], fill=(0, 0, 0, 150))
    im = Image.alpha_composite(im, band); d = ImageDraw.Draw(im)
    d.text((6, 3), top, font=F_T, fill=(255, 255, 255))
    for j, line in enumerate(lines):
        col = (255, 255, 255) if j < len(lines) - 1 or ok is None else ((120, 230, 120) if ok else (255, 130, 120))
        d.text((6, H - 16 * (len(lines) - j) - 2), line, font=F_S, fill=col)
    return np.asarray(im.convert("RGB"))


class Camera:
    def __init__(self, u, size=PANEL):
        self.u, self.r = u, mujoco.Renderer(u.model, size, size)

    def __call__(self):
        self.r.update_scene(self.u.data, camera=CAM)
        return np.flipud(self.r.render()).copy()          # Meta-World's cameras render upside down


def grid(panels, cols):
    """Panels (lists of frames) side by side, each held on its last frame until the longest ends."""
    T = max(len(p) for p in panels); H, W, _ = panels[0][0].shape
    rows = -(-len(panels) // cols); out = []
    for t in range(T):
        canvas = np.full((rows * H, cols * W, 3), 255, np.uint8)
        for j, p in enumerate(panels):
            r, c = divmod(j, cols); canvas[r * H:(r + 1) * H, c * W:(c + 1) * W] = p[min(t, len(p) - 1)]
        out.append(canvas)
    return out


def save(frames, name, hold=25):
    os.makedirs(OUT, exist_ok=True)
    frames = frames + [frames[-1]] * hold
    ims = [Image.fromarray(f).quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    ims[0].save(os.path.join(OUT, name + ".gif"), save_all=True, append_images=ims[1:], duration=MS, loop=0,
                optimize=True)
    Image.fromarray(frames[-1]).save(os.path.join(OUT, name + "_end.png"))
    print(f"wrote {name}.gif ({len(frames)} frames, {os.path.getsize(os.path.join(OUT, name + '.gif')) / 1e6:.1f} MB)")


def episode(mind, task, seed=0, label=""):
    """One first episode of a task, rendered: MU's view of the scene, then every EVERY-th step with what it is doing."""
    pool = MWPool(1, task, seed=seed); O, _ = pool.reset([seed]); u = pool.envs[0].unwrapped; cam = Camera(u)
    start = cam(); frames = []

    def watch(u_, what):
        if what["t"] % EVERY == 0 or what["won"]:
            ok = True if what["won"] else None
            act = f"step {what['t']}: success" if what["won"] else f"step {what['t']}: {what['verb'].replace('_', ' ')}"
            frames.append((cam(), what, act, ok))
    out = mind.attempt(pool, 0, O[0], watch=watch); g = out["scene"]
    title = f"{short(task)}{label}"
    head = [caption(start, title, [f"thinks: {saw(g)}", "", ""])] * 12
    body = [caption(f, title, [f"saw: {saw(g)}", f"recalled: {w['verb'].replace('_', ' ')} ({story(w['analog'])})"
                               if w["verb"] != "wait" else "it failed: waits, then another way", act], ok)
            for f, w, act, ok in frames]
    if not out["success"]:
        body.append(caption(frames[-1][0], title, [f"saw: {saw(g)}", f"tried: {', '.join(out['tried'][:4])}",
                                                   "no success in 500 steps"], False))
    pool.close()
    return head + body, out


def thought(task, seed=0):
    """MU's thought experiments in one scene, rendered (every 5th imagined step, the first 100 of each)."""
    pool = MWPool(1, task, seed=seed); pool.reset([seed]); u = pool.envs[0].unwrapped; cam = Camera(u, 300)
    frames = []

    def watch(u_, n, label):
        if n % 5 == 0 and n <= 100:
            frames.append(caption(cam(), f"{short(task)}: thought experiments", [f"imagines: {label}", ""]))
    g = MM.probe_world(pool, 0, watch=watch)
    end = caption(cam(), f"{short(task)}: thought experiments", [f"sees: {saw(g)}", f"{g.steps} imagined steps"], True)
    pool.close()
    return frames + [end] * 20


def project(u, cam, p, size):
    """Pixel (column, row) of world point p in camera `cam`'s image (after the flip): MuJoCo cameras look along their
    -z, with y up."""
    m, d = u.model, u.data; c = m.camera(cam).id
    q = d.cam_xmat[c].reshape(3, 3).T @ (np.asarray(p) - d.cam_xpos[c])
    f = size / 2 / np.tan(np.deg2rad(m.cam_fovy[c]) / 2)
    return size / 2 + f * q[0] / -q[2], size / 2 + f * q[1] / -q[2]      # rows: the render is flipped


def mark(img, xy, color, r=6):
    im = Image.fromarray(img); d = ImageDraw.Draw(im); x, y = xy
    d.line([x - r, y - r, x + r, y + r], fill=color, width=3); d.line([x - r, y + r, x + r, y - r], fill=color, width=3)
    return np.asarray(im)


def hidden(task, mem, gut, seed=0, show=(1, 4)):
    """Goals from feel, rendered: the goal hidden, MU's adaptation episodes `show` (it feels its way; its belief is the
    red cross), then its first evaluation episode, without reward. The green dot is the true goal, shown to the reader,
    never to MU."""
    from step1.external.mw_feel import Feel
    m = MM.MWMind(copy.deepcopy(mem), copy.deepcopy(gut))
    pool = MWPool(1, task, seed=seed, goal_hidden=True); pool.reset([seed]); pool.hold_task()
    u = pool.envs[0].unwrapped; cam = Camera(u); feel = None; frames = []; title = f"{short(task)}: goal hidden"

    def watcher(label, felt):
        def watch(u_, what):
            if what["t"] % 5 and not (what["won"] and not felt):
                return
            img = cam(); g = feel.guess()
            if g is not None:
                img = mark(img, project(u_, CAM, g[1] + (np.array([0, 0, -0.045]) if g[0] == "hand" else 0), PANEL),
                           (230, 40, 40))
            r = f"reward felt {feel.R[-1]:.1f}" if felt and feel.R else "no reward felt"
            about = "" if g is None else ("the hand's" if g[0] == "hand" else "a thing's")
            frames.append(caption(img, title, [label, f"{r}; goal {about}".rstrip("; goal "),
                                               f"step {what['t']}" + (": success" if what["won"] and not felt else "")],
                                  True if (what["won"] and not felt) else None))
        return watch
    for e in range(1, 11):
        O, _ = pool.reset([seed]); feel = feel or Feel(pool.layout.n_obj)
        m.live(pool, 0, feel, O[0], felt_reward=True,
               watch=watcher(f"adaptation {e} of 10: feeling its way", True) if e in show else None)
    O, _ = pool.reset([seed])
    out = m.live(pool, 0, feel, O[0], felt_reward=False, watch=watcher("evaluation: goes where it believes", False))
    pool.close()
    return frames + [frames[-1]] * 15, out


if __name__ == "__main__":
    # thought experiments
    save(grid([thought("drawer-open-v3"), thought("lever-pull-v3")], 2), "mu_thought_experiments")
    # ML10 transfer: play only in the training scenes; each test task from that mind
    memory, gut, _ = MM.grow(list(ED.ML10_V3["train"]))
    panels, outs = [], []
    for task in ED.ML10_V3["test"]:
        f, o = episode(MM.MWMind(copy.deepcopy(memory), copy.deepcopy(gut)), task, label=" (never played)")
        panels.append(f); outs.append(o)
    note = np.full((PANEL, PANEL, 3), 255, np.uint8)
    txt = ("MU played only in ML10's ten\ntraining scenes, with no reward.\nThese five tasks it never played.\n\n"
           "In each, it imagines pushes\nand a lift to see what the\nthing does, recalls a story\nfrom play that maps onto it,"
           "\nand acts. When an approach\ngets stuck, it changes it.\n\nFirst episodes: "
           f"{sum(o['success'] for o in outs)} of 5.")
    im = Image.fromarray(note); ImageDraw.Draw(im).multiline_text((10, 12), txt, font=font(13), fill=(20, 20, 20),
                                                                 spacing=3)
    panels.append([np.asarray(im)])
    save(grid(panels, 3), "mu_ml10_transfer")
    # goals from feel: the goal hidden; MU played only in ML10's training scenes
    memory, gut, _ = MM.grow(list(ED.ML10_V3["train"]))
    save(grid([hidden(t, memory, gut)[0] for t in ("pick-place-v3", "drawer-open-v3", "reach-v3")], 3),
         "mu_goals_from_feel")
    # MT10: play in one scene of each; the first episode of each task after play
    memory, gut, _ = MM.grow(list(ED.MT10_V3))
    panels = [episode(MM.MWMind(copy.deepcopy(memory), copy.deepcopy(gut)), task)[0] for task in ED.MT10_V3]
    save(grid(panels, 5), "mu_mt10")
