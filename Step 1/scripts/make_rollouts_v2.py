"""Rollout videos of the new results (OBS 5.81): what the agents ACTUALLY did, re-simulated with a camera -> figures/rollouts_v2/

  python "Step 1/scripts/make_rollouts_v2.py" polished [--root "Step 1/results/mind3_remote/mind3/stable"] [--rl ppo]
  python "Step 1/scripts/make_rollouts_v2.py" glass [--seed 180]
  python "Step 1/scripts/make_rollouts_v2.py" changed [--task press] [--root "Step 1/results/mind4_remote/mind4/stable"]

polished: push's POLISHED TABLE (every puck slides further; pushed as usual it falls off the edge). The exact polished pucks
of a seed are rebuilt from the seed (the runner's own generator), and on one puck where MU-2 with anxiety kept it on the
table while MU-2 without anxiety and a trained deep-RL agent pushed it off, each agent's recorded actions are re-simulated
with a camera (the benchmark's own physics; lights, sky and floor added for the camera only). Output: a three-panel GIF and
MP4, and a contact sheet (PNG) of each panel's last frame.
glass: WORDS GROUNDED IN FEELING (OBS 5.72, 5.79). The never-seen glass brick (a brick's looks; breaks at 6-8 N) met by three
children raised the same way except for words: told "fragile" by a parent who named things from its own felt knowledge;
not told; told, but raised without naming (the word has no felt meaning).
changed: THE CHANGED WORLD (E1, OBS 5.79/5.82): a changed object (cold button, sticky lid, swollen drawer, wet puck or
brick) where MU-2 got it right at the first try because one earlier surprise made it doubt its old memories, while the same
mind without emotion still acted on the stale memory.
"""
from __future__ import annotations

import argparse, glob, json, sys
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_suite_videos as V                                                   # noqa: E402
from step1.mubench.env import sample_object                                     # noqa: E402
from step1.mubench.tasks import get_task                                        # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures" / "rollouts_v2"
V.NAMES.update({"mu2e15_noemo": "Same mind, no emotion", "mu2w_told": 'Told "fragile"', "mu2w_untold": "Not told",
                "mu2w_ungrounded": 'Told, but never taught the word', "mu2e15": "MU-2 with anxiety", "mu2e13": "MU-2 without anxiety", "ppo": "PPO (trained, 3,000)",
                "mfec": "Episodic control (trained)", "varibad": "VariBAD (trained, 3,000)", "mu2e5_noemo": "MU-2, no emotion"})


def polished_stream(seed, n=40):
    T = get_task("push", "v2"); known = [f for f in T.families if f.name not in tuple(T.lookalike)]
    arng = np.random.default_rng(40_000 + seed)
    return [T.change_all(sample_object(known[i], arng)) for i in arng.integers(0, len(known), n)]


def pick(root, agents):
    """(seed, index) of a polished puck: the first agent kept it on the table (no fall, success), every other agent pushed
    it off. Prefers objects where the first agent felt first and the others did not."""
    best = None
    for f in sorted(glob.glob(f"{root}/push/mubench/mubench_{agents[0]}_seeds*.json")):
        seed = int(f.split("seeds")[-1].split(".")[0])
        rows = {}
        for a in agents:
            g = glob.glob(f"{root}/push/mubench/mubench_{a}_seeds{seed}.json")
            if not g:
                break
            rows[a] = json.load(open(g[0]))[a][0]["changed_all_rows"]
        if len(rows) < len(agents):
            continue
        for i in range(len(rows[agents[0]])):
            a0 = rows[agents[0]][i]
            if not a0["family"].endswith("_polished") or not a0["success"] or a0["broke"]:
                continue
            if all(rows[b][i]["broke"] for b in agents[1:]):
                score = 2 * any(t["kind"] == "probe" for t in a0["trail"]) + (a0["first_try"] == "held")
                if best is None or score > best[0]:
                    best = (score, seed, i, {a: rows[a][i]["trail"] for a in agents})
    return best


_film = V.film


def film_crush(task, env, renderer, cam, obj, kind, F, every):
    """V.film, and in grasp a crushed object is drawn crushed (darkened, half transparent; for the camera only: the grasp
    environment does not redraw a broken object, while press, twist and drawer do)."""
    frames, felt = _film(task, env, renderer, cam, obj, kind, F, every)
    if task == "grasp" and felt.get("broke"):
        g = env.gid["objg"]; rgba = env.model.geom_rgba[g].copy()
        env.model.geom_rgba[g] = [0.35 * rgba[0], 0.35 * rgba[1], 0.35 * rgba[2], 0.45]
        renderer.update_scene(env.data, camera=cam); end = renderer.render().copy()
        env.model.geom_rgba[g] = rgba
        frames = frames[:-10] + [end] * 10
    return frames, felt


V.film = film_crush


def glass_brick(seed, i=0, n_test=10):
    """The words test's never-seen glass bricks for a seed (run_words' own generator)."""
    from step1.mubench.env import DECEPTIVE
    tg = np.random.default_rng(62_000 + 97 * seed)
    return [sample_object(DECEPTIVE[0], tg) for _ in range(n_test)][i]


def strip(panels_steps, scale=0.5):
    """Rows = agents, columns = their successive actions (the captioned end frame of each): "slip, slip, held" vs "held"."""
    rows = [[im.resize((int(im.width * scale), int(im.height * scale))) for im in steps] for steps in panels_steps]
    w, h = rows[0][0].size; ncol = max(len(r) for r in rows)
    out = Image.new("RGB", (ncol * (w + 6), len(rows) * (h + 6)), (250, 250, 248))
    for i, r in enumerate(rows):
        for j, im in enumerate(r):
            out.paste(im, (j * (w + 6), i * (h + 6)))
    return out


def step_ends(frames, trail):
    """The captioned end frame of each action of an episode (V.episode holds each action's end for 10 frames)."""
    n = len([t for t in trail if t["kind"] in ("probe", "grasp")]); ends = []; k = len(frames)
    # each action contributes (its frames) and ends with 10 identical captioned frames; walk back from the end
    idx = [i for i in range(len(frames) - 1) if frames[i].tobytes() != frames[i + 1].tobytes()] + [len(frames) - 1]
    marks = [i for i in range(len(frames)) if (i + 1 == len(frames)) or (i + 1 < len(frames) and i - 9 >= 0 and
             all(frames[i - q].tobytes() == frames[i].tobytes() for q in range(10)) and frames[i + 1].tobytes() != frames[i].tobytes())]
    return [frames[i] for i in marks][-n:] if marks else [frames[-1]]


def side_by_n(panels):
    n = max(len(p) for p in panels); panels = [p + [p[-1]] * (n - len(p)) for p in panels]
    W, H = panels[0][0].size; out = []
    for fr in zip(*panels):
        im = Image.new("RGB", (len(panels) * W + 8 * (len(panels) - 1), H), (250, 250, 248))
        for k, x in enumerate(fr):
            im.paste(x, (k * (W + 8), 0))
        out.append(im)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["polished", "glass", "changed"])
    ap.add_argument("--task", default="press")
    ap.add_argument("--seed", type=int, default=180)
    ap.add_argument("--root", default=str(ROOT / "Step 1/results/mind3_remote/mind3/stable"))
    ap.add_argument("--rl", default="ppo")
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "glass":
        return glass(a.seed)
    if a.what == "changed":
        return changed(a.task, a.root if "mind3" not in a.root else str(ROOT / "Step 1/results/mind4_remote/mind4/stable"))
    agents = ["mu2e15", "mu2e13", a.rl]
    got = pick(a.root, agents)
    if got is None:
        print("no contrasting puck found"); return
    _, seed, i, trails = got
    obj_seed = polished_stream(seed)[i]
    t, env = V.make_env("push", seed)
    renderer = mujoco.Renderer(env.model, height=V.H, width=V.W)
    look, dist, az, el, every = V.CAM["push"]
    cam = mujoco.MjvCamera(); cam.lookat[:] = look; cam.distance, cam.azimuth, cam.elevation = dist, az, el
    panels = []
    for ag in agents:
        obj = polished_stream(seed)[i]                                   # a fresh copy: each agent meets the same puck
        panels.append(V.episode("push", env, renderer, cam, obj, trails[ag], ag, every))
        print(f"{V.NAMES[ag]:28s} {[(x['kind'], x['F'], x['out']) for x in trails[ag] if x['kind'] in ('probe', 'grasp')]}")
    frames = side_by_n(panels)
    name = OUT / f"polished_table_anxiety_vs_none_vs_{a.rl}"
    V.save(frames, name)
    side_by_n([[p[-1]] for p in panels])[0].save(str(name) + "_end.png")
    strip([step_ends(p, trails[ag]) for p, ag in zip(panels, agents)]).save(str(name) + "_steps.png")
    renderer.close()
    print(f"seed {seed}, polished puck #{i} ({obj_seed.family}) -> {name}.gif / .mp4 / _end.png")


def changed(task, root, agents=("mu2e15", "mu2e15_noemo")):
    V.NAMES["mu2e15"] = "MU-2 with emotion"
    T = get_task(task, "v2"); known = [f for f in T.families if f.name not in tuple(T.lookalike)]
    native = {f.name for f in T.families}; best = None
    for f in sorted(glob.glob(f"{root}/{task}/mubench/mubench_{agents[0]}_seeds*.json")):
        seed = int(f.split("seeds")[-1].split(".")[0])
        g = glob.glob(f"{root}/{task}/mubench/mubench_{agents[1]}_seeds{seed}.json")
        if not g:
            continue
        A = json.load(open(f))[agents[0]][0]["changed_rows"]; B = json.load(open(g[0]))[agents[1]][0]["changed_rows"]
        seen = {}
        for i, (x, y) in enumerate(zip(A, B)):
            if x["family"] in native:
                continue
            seen[x["family"]] = seen.get(x["family"], 0) + 1
            if x["first_try"] == "held" and not x["broke"] and y["first_try"] != "held":
                score = seen[x["family"]] + 2 * y["broke"] + (y["attempts"] - x["attempts"])
                if best is None or score > best[0]:
                    best = (score, seed, i, x["trail"], y["trail"], seen[x["family"]])
    if best is None:
        print("no contrasting changed object found"); return
    _, seed, i, ta, tb, kth = best
    crng = np.random.default_rng(30_000 + seed)
    objs = [T.change(sample_object(known[j], crng)) for j in crng.integers(0, len(known), 40)]
    t, env = V.make_env(task, seed)
    renderer = mujoco.Renderer(env.model, height=V.H, width=V.W)
    look, dist, az, el, every = V.CAM[task]
    cam = mujoco.MjvCamera(); cam.lookat[:] = look; cam.distance, cam.azimuth, cam.elevation = dist, az, el
    panels = []
    for ag, tr in zip(agents, (ta, tb)):
        crng = np.random.default_rng(30_000 + seed)
        obj = [T.change(sample_object(known[j], crng)) for j in crng.integers(0, len(known), 40)][i]
        panels.append(V.episode(task, env, renderer, cam, obj, tr, ag, every))
        print(f"{V.NAMES[ag]:28s} {[(x['kind'], x['F'], x['out']) for x in tr if x['kind'] in ('probe', 'grasp')]}")
    name = OUT / f"changed_{task}_emotion_vs_none"
    V.save(side_by_n(panels), name)
    side_by_n([[p[-1]] for p in panels])[0].save(str(name) + "_end.png")
    strip([step_ends(p, tr) for p, tr in zip(panels, (ta, tb))]).save(str(name) + "_steps.png")
    renderer.close()
    print(f"seed {seed}, changed object #{i} ({objs[i].family}, encounter {kth} of its kind) -> {name}.gif / .mp4 / _end.png")


def glass(seed):
    root = ROOT / "Step 1/results/mind2_remote/mind2/words/mubench"
    arms = ["mu2w_told", "mu2w_untold", "mu2w_ungrounded"]
    trails = {a: json.load(open(root / f"mubench_{a}_seeds{seed}.json"))[a][0]["words"]["test_rows"][0]["trail"] for a in arms}
    obj = glass_brick(seed)
    t, env = V.make_env("grasp", seed)
    renderer = mujoco.Renderer(env.model, height=V.H, width=V.W)
    look, dist, az, el, every = V.CAM["grasp"]
    cam = mujoco.MjvCamera(); cam.lookat[:] = look; cam.distance, cam.azimuth, cam.elevation = dist, az, el
    panels = []
    for a in arms:
        panels.append(V.episode("grasp", env, renderer, cam, glass_brick(seed), trails[a], a, every))
        print(f"{V.NAMES[a]:32s} {[(x['kind'], x['F'], x['out']) for x in trails[a] if x['kind'] in ('probe', 'grasp')]}")
    name = OUT / "glass_brick_told_vs_untold_vs_ungrounded"
    V.save(side_by_n(panels), name)
    side_by_n([[p[-1]] for p in panels])[0].save(str(name) + "_end.png")
    strip([step_ends(p, trails[a]) for p, a in zip(panels, arms)]).save(str(name) + "_steps.png")
    renderer.close()
    print(f"seed {seed}, glass brick (m {obj.mass:.2f} kg, breaks at {obj.break_force:.1f} N) -> {name}.gif / .mp4 / _end.png")


if __name__ == "__main__":
    main()
