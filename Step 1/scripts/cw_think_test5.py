"""MU-3, week 1 (math/18_mu_thinks.md, ADR-E55): predictions T1 (one-shot transfer by isomorphism) and T2 (towers by
composition) on CausalWorld's own worlds.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_think_test5.py --task pick_and_place \\
      --model results/cw_objects5/objworld7.pt --hand results/cw_objects5/hand7.pt \\
      --plays results/cw_objects5,results/cw_objects5/play2 [--protocols P0] [--final 20] [--out results/cw_think5]

MU's felt memory holds only its own lucky lifts from play (every play record in --plays: a block that rose 3 cm or
more, pinched by two or more fingers). Facing a task, MU-3 composes subgoals from the goals (core knowledge: supporters
first; supported goals placed, goals in the air held; carried over what stands in between), recalls felt lifts by
size, maps each onto the block by its structure (opposite faces stay opposite), imagines the candidates in the learned
world and hand models, and acts the best by events, steered by surprise and frustration.

Episodes last as long as CausalWorld's own default for the task (EPISODE). Reported per protocol (or D-world):
CausalWorld's last fractional success per world; whether the first attempt met its
subgoal (T1: at least 30% in pick-and-place and stacking2, where blind search scored 0); lift-offs; attempts; events.
Results: <out>/think_<task><tag>.json.

With --mind3 <life dir> (cw_think_life5): MU-3 with its body and the emotion grown in that life (cw_mind3). The body is
felt, never obeyed (TestBody: the hand is CausalWorld's, as the published agents' is), starting each test from the same
standard body. Arms: emotion (the acts its pooled committee is sure of, kappa --safe), fixed (the habit, with the same
body and feeling beside it), z_mean (the feeling held at the life's mean), z_shuffle (the feelings swapped between
robots). Without it: MU-3 alone, as before (--hold_i, --tilt_grip: cw_think's options; default MU-3 v8).

With --gut <life dir> (cw_think_life5 --mind gut): MU-3 with the stories and the gut grown in that life (cw_gut),
frozen: nothing is written while it is tested, so every world meets the same mind. --plays defaults to
<life>/felt_memory.pkl, the felt memory it lived with. --lesion gut (or MU_LESION=gut) removes the gut's say, as on Meta-World. A life that
learned its grips (cw_think_life5 --grip learned) is tested with its motor gut, frozen too (cw_motor.GripMind).

**Worlds.** Protocol i's world j is CausalWorld's protocol under numpy seed 10,000 i + j: the development worlds, the
same in every test since OBS 5.85 (P0's first 20 were MU-3 v1-v8's development worlds). A D-world's is
3,000,000 + 1,000 k + j. With --lockbox, the lockbox worlds: 9,000,000 + 10,000 i + j and 9,500,000 + 1,000 k + j.
No script or queue in the repository drew a seed in 9,000,000-9,999,999 before 2026-10-27 (play 2,000,000+, D-worlds
3,000,000+, MU v2's practice 1,000,000+ and 4,000,000+, MU v4's lives 6,000,000+, MU-3's lives 7,000,000+, MU v2's
parent's draws up to 8,100,000).
Lockbox results go to their own file (<out>/think_<task><tag>_lockbox.json), so they never mix with development ones.
"""
from __future__ import annotations

import argparse, glob, json, os, pickle, sys, time
from collections import Counter
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_think as TK                                       # noqa: E402
from step1.external.cw_objects import objects                                   # noqa: E402
import cw_objplan_test5 as T                                                    # noqa: E402


EPISODE = {"pushing": 250, "picking": 250, "pick_and_place": 500, "stacking2": 500, "towers": 1250}
# CausalWorld's own episode length per task at 25 Hz (skip_frame 10), read from each task's default (2026-10-19,
# results/cw_think5/episode_lengths.txt): the time the published agents had. Other tasks: 250 steps.
LOCKBOX, LOCKBOX_D = 9_000_000, 9_500_000             # the lockbox worlds' seeds start here (see the docstring)
DEV_FROM = int(os.environ.get("CW_DEV_FROM", "0"))     # (OBS 5.286) fresh development worlds: from the j-th on
LOCK_FROM = int(os.environ.get("CW_LOCK_FROM", "0"))   # a fresh lockbox: its worlds from the j-th on (OBS 5.233: 50,
                                                       # never touched; 0: the lockbox of OBS 5.219)


def world_seeds(pr, n, lockbox=False):
    """The numpy seeds of a protocol's (or a D-world's) first n test worlds: development, or the lockbox (from its
    LOCK_FROM-th world on)."""
    j0 = LOCK_FROM if lockbox else DEV_FROM
    if pr in T.PROTOCOLS:
        return [(LOCKBOX if lockbox else 0) + 10_000 * T.PROTOCOLS.index(pr) + j for j in range(j0, j0 + n)]
    return [(LOCKBOX_D if lockbox else 3_000_000) + 1_000 * T.GOALS.index(pr) + j for j in range(j0, j0 + n)]


def gut_mind(life, wm, hand, mem, E, device="cpu", lesion=None, task="", hold_i=None, tilt_grip=None, grip="", **kw):
    """A life's grown mind (cw_think_life5 --mind gut) for testing: its stories and gut, frozen; the life's hold_i and
    tilt_grip unless given. A life that learned its grips is tested with its motor gut (cw_motor.GripMind, frozen too);
    grip "designed" or "learned" overrides that. Returns the mind and the life's notes."""
    from step1.external import cw_gut as CG
    path = os.path.join(life, "gut_mind.pkl")
    stories, gut, info = CG.load_mind(path); motor = CG.load_motor(path)
    kw.update(stories=stories, gut=gut, frozen=True, lesion=lesion, task=task, device=device,
              hold_i=info.get("hold_i") if hold_i is None else hold_i,
              tilt_grip=info.get("tilt_grip") if tilt_grip is None else tilt_grip)
    if (grip or ("learned" if motor is not None else "designed")) == "learned":
        from step1.external import cw_motor as CM
        return CM.GripMind(wm, hand, mem, E, motor=motor, **kw), dict(info, grip="learned")
    return CG.GutMind(wm, hand, mem, E, **kw), info


def felt_memory(dirs, log, min_rise=0.03):
    """Every lucky lift in the play records under dirs (not their failed 'raised' play), or a felt memory saved
    before (a .pkl: MU's memory is its episodes, so it travels as they are; cw_think_life5 saves the one it lived
    with)."""
    if dirs.endswith(".pkl"):
        mem = pickle.load(open(dirs, "rb"))
        log(f"memory: {len(mem)} felt lifts from {dirs}")
        return mem
    mem = TK.Memory()
    for d in dirs.split(","):
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            z = np.load(f)
            if "tips2" not in z.files:
                continue
            eps = TK.lift_episodes(z["mov"], z["tips"], z["cmd"], n=64, ep_len=250, min_rise=min_rise,
                                   source=os.path.relpath(f))
            mem.write_all(eps)
            log(f"memory: {len(eps)} felt lifts from {os.path.relpath(f)}")
    return mem


RICH = ("phase", "success", "x", "y", "z", "yaw", "t0x", "t0y", "t0z", "t1x", "t1y", "t1z", "t2x", "t2y", "t2z",
        "plan_gx", "plan_gy", "plan_gz", "release", "depth", "stall", "frustration",
        "face0", "face1", "face2", "lat0", "lat1", "lat2", "hfrac0", "hfrac1", "hfrac2", "use0", "use1", "use2")


def rich_row(mind, ob, ph, fs):
    """CW_STEP_LOG=2 (a diagnosis only), per world (RICH): the phase, the success, the block's place and yaw, the three
    fingertips, the plan's goal, whether the plan lets go there, its squeeze depth, the stall and the frustration, and the
    chosen grip (each finger's face, place across it, height on it, and whether it grips)."""
    W = len(fs); blk = ob["movable"][:, 0]; P = getattr(mind, "plan", None)
    yaw = np.array([float(TK.yaw_of(q)) for q in blk[:, 6:10]])
    num = lambda x: x.detach().cpu().numpy().astype(float) if torch.is_tensor(x) else np.asarray(x, float)
    pg = num(P.goal) if P is not None else np.full((W, 3), np.nan)
    rel = num(P.release) if P is not None else np.full(W, np.nan)
    dep = num(P.depth) if P is not None else np.full(W, np.nan)
    return np.concatenate([np.asarray(ph, float)[:, None], np.asarray(fs, float)[:, None], blk[:, 3:6], yaw[:, None],
                           np.asarray(ob["tips"], float).reshape(W, 9), pg, rel[:, None], dep[:, None],
                           num(getattr(mind, "stall", np.zeros(W)))[:, None],
                           num(getattr(mind, "frustration", np.zeros(W)))[:, None],
                           *[num(getattr(P, f)) if P is not None else np.full((W, 3), np.nan)
                             for f in ("face", "lat", "hfrac", "use")]], 1)


def gif_frame(fr, title, fs, phase, depth):
    """CW_GIF_DIR (pictures only): a rendered frame with its caption: the arm, protocol, world and time, the fractional
    success, the controller's phase and the squeeze."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(fr); d = ImageDraw.Draw(im, "RGBA"); f = ImageFont.load_default(); w = im.size[0]
    d.rectangle([0, 0, w, 30], fill=(255, 255, 255, 215)); d.text((6, 4), title, fill=(10, 10, 10), font=f)
    col = (30, 150, 90) if fs > 0.9 else (150, 120, 40) if fs > 0.3 else (90, 90, 90)
    d.text((6, 17), f"success {fs:.2f}  {TK.PHASES[int(phase)] if 0 <= int(phase) < len(TK.PHASES) else ''}  "
                    f"squeeze {100 * depth:.1f} cm", fill=col, font=f)
    return im


def still_of(ob):
    """Each world's block size, goal place, goal size and goal yaw (CW_STEP_LOG=2)."""
    b, g = ob["movable"][:, 0], ob["goal"][:, 0]
    return dict(size=np.round(b[:, 0:3], 4).tolist(), goal=np.round(g[:, 3:6], 4).tolist(),
                goal_size=np.round(g[:, 0:3], 4).tolist(), goal_yaw=[round(float(TK.yaw_of(q)), 4) for q in g[:, 6:10]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pick_and_place")
    ap.add_argument("--model", default="results/cw_objects5/objworld7.pt")
    ap.add_argument("--hand", default="results/cw_objects5/hand7.pt")
    ap.add_argument("--plays", default="", help="play records or a felt memory (.pkl); default: the --gut life's own, "
                    "else results/cw_objects5,results/cw_objects5/play2 (MU-3 v7's, whose play saw space B)")
    ap.add_argument("--protocols", default="P0")
    ap.add_argument("--final", type=int, default=20)
    ap.add_argument("--ep", type=int, default=0, help="steps per episode; 0: the task's own (EPISODE)")
    ap.add_argument("--imagine", type=int, default=1)
    ap.add_argument("--H", type=int, default=60)
    ap.add_argument("--out", default="results/cw_think5")
    ap.add_argument("--tag", default="")
    ap.add_argument("--mind3", default="", help="a MU-3 life's directory (mind3.pt): MU-3 with its body and emotion")
    ap.add_argument("--arm", default="emotion", choices=["emotion", "fixed", "z_mean", "z_shuffle"])
    ap.add_argument("--safe", type=float, default=2.0)
    ap.add_argument("--hold_i", type=float, default=None, help="cw_think's felt weight (default: the life's, else off)")
    ap.add_argument("--tilt_grip", type=int, default=None)
    ap.add_argument("--gut", default="", help="a life with the gut (cw_think_life5 --mind gut): its stories and gut, frozen")
    ap.add_argument("--lesion", default=None, help="gut: the gut's say removed (default: the environment's MU_LESION)")
    ap.add_argument("--lockbox", action="store_true", help="the lockbox worlds (seeds 9,000,000+), touched once")
    ap.add_argument("--grip", default="", choices=["", "designed", "learned"],
                    help="gut: the grip (default: the life's own; learned if it holds a motor gut)")
    a = ap.parse_args()
    a.ep = a.ep or EPISODE.get(a.task, 250)
    a.plays = a.plays or (os.path.join(a.gut, "felt_memory.pkl") if a.gut else "results/cw_objects5,results/cw_objects5/play2")
    torch.set_num_threads(int(os.environ.get("MU3_THREADS", "2")))   # tiny CPU geometry: threads only contend (2026-10-19:
                                                                     # 24 threads a process made hard protocols crawl)
    from step1.external.cw_client import CWPool
    import cw_pilot as P
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    mem = felt_memory(a.plays, log)
    log(f"memory: {len(mem)} felt lifts in all; best rose {max((e.rise for e in mem.episodes), default=0) * 100:.0f} cm")
    wm = T.load_model(a.model, dev) if a.imagine else None
    hand = T.load_hand(a.hand, dev) if a.imagine else None
    ih_path = os.environ.get("MU_IMAGINE_HAND", "")                       # (OBS 5.283) imagination's own hand
    if ih_path == "auto":                                                 # (grasping play's; the body keeps --hand):
        ih_path = os.path.join(os.path.dirname(a.model), "imagine_hand.pt")   # "auto", beside the world model
    IH = T.load_hand(ih_path, dev) if ih_path and a.imagine else None
    jd_path = os.environ.get("MU_JUDGE", "")                              # (ADR-E87) the felt judge: a
    if jd_path == "auto":                                                 # deliberate practice's tries,
        jd_path = os.path.join(os.path.dirname(a.model), "judge.json")     # "auto" beside the world model
    if jd_path:
        from step1.external import cw_judge as CJ
        JD = CJ.Judge.load(jd_path, worlds=int(os.environ.get("MU_JUDGE_WORLDS", "96")))
        log(f"the felt judge chooses grips: {jd_path}, " + ", ".join(f"{t} {len(v[1])} tries" for t, v in JD.data.items()))
    else:
        JD = None
    if IH is not None:
        log(f"imagination imagines with the hand {ih_path}; the body's is {a.hand}")
    ck = torch.load(os.path.join(a.mind3, "mind3.pt"), map_location=dev, weights_only=False) if a.mind3 else {}
    hold_i = a.hold_i if a.hold_i is not None else ck.get("hold_i", None)
    tilt_grip = (bool(a.tilt_grip) if a.tilt_grip is not None else ck.get("tilt_grip", None))
    if ck:
        from step1.external import cw_mind3 as M3
        from step1.external import cw_mu4 as M4
        aff = M3.load_affect3(ck, dev)
        bt = ck["body_task"]; bp = M4.BodyParams(**(bt[a.task] if a.task in bt else {**next(iter(bt.values())), "k_f": 0.01}))
        log(f"MU-3 with its body and emotion from {a.mind3}: arm {a.arm}, kappa {a.safe}, {aff.heads} heads; body {bp}")
    if a.gut:                                       # the grown mind, frozen: loaded once, never written
        g_mind, g_info = gut_mind(a.gut, wm, hand, mem, a.final, device=dev, lesion=a.lesion, task=a.task, hold_i=hold_i,
                                  tilt_grip=tilt_grip, grip=a.grip, H=a.H, imagine_on=bool(a.imagine))
        log(f"MU-3 with the stories and the gut grown in {a.gut} ({len(g_mind.stories)} stories, {len(g_mind.intuition)} "
            f"felt instances, {g_info.get('rounds')} rounds), frozen; lesions {sorted(g_mind.lesion) or 'none'}; "
            f"hold_i {g_mind.hold_i}, tilt_grip {g_mind.tilt_grip}; grip {g_info.get('grip', 'designed')}"
            + (f" ({len(g_mind.motor)} felt grips)" if hasattr(g_mind, "motor") else ""))
    pool = CWPool(a.final, {"task_generator_id": a.task}, P.WORLD); lay = pool.describe()
    out_f = os.path.join(a.out, f"think_{a.task}{a.tag}{'_lockbox' if a.lockbox else ''}.json")
    res = json.load(open(out_f)) if os.path.exists(out_f) else {}
    asked = a.protocols.split(",")
    worlds = ([p for p in asked if p in T.PROTOCOLS and not (a.task == "stacking2" and p == "P3")] if a.task in T.BENCH
              else [p for p in asked if p in T.GOALS] or T.GOALS[:1])
    for pr in worlds:
        if pr in res:
            continue
        t0 = time.time()
        seeds = world_seeds(pr, a.final, a.lockbox)
        O = T.start(pool, lay, a.task, [pr] * a.final, seeds)
        ob = objects(O, lay)
        if ck:
            mind = M3.Mind3(wm, hand, mem, a.final, affect=aff, device=dev, fixed=a.arm == "fixed",
                            lesion=a.arm if a.arm.startswith("z_") else None, z_ref=ck.get("z_ref"), safe=a.safe,
                            explore=False, H=a.H, imagine_on=bool(a.imagine), rng=np.random.default_rng(0),
                            hold_i=hold_i, tilt_grip=tilt_grip)
            body = M3.TestBody(a.final, bp); body.standard()
        elif a.gut:                                 # every protocol thought from the same seed, as the others are
            mind = g_mind; mind.rng = np.random.default_rng(0); mind.n_fast = mind.n_slow = 0
            if hasattr(mind, "motor"):
                mind.n_motor_fast = 0
        else:
            mind = TK.Thinker(wm, hand, mem, a.final, device=dev, H=a.H, imagine_on=bool(a.imagine),
                              rng=np.random.default_rng(0), hold_i=hold_i, tilt_grip=tilt_grip)
        if JD is not None:                          # (MU_JUDGE) frozen: nothing is written at test
            mind.judge = JD
        if IH is not None:                          # (MU_IMAGINE_HAND) thinking and seeing imagine with it
            mind.imagine_hand = IH
            if hasattr(mind, "probe_hand"):
                mind.probe_hand = IH
        mind.reset(ob)
        fs = np.zeros(a.final); n_calls = 0
        gif_dir = os.environ.get("CW_GIF_DIR"); gif_every = int(os.environ.get("CW_GIF_EVERY", "3"))   # (pictures only)
        gif = [[] for _ in range(a.final)] if gif_dir else None
        slog = os.environ.get("CW_STEP_LOG", "0")      # (a diagnosis only, OBS 5.243; 2: the hand and the plan too)
        steplog = [] if slog in ("1", "2") else None; statics = None
        for t in range(a.ep):
            if ck:                                  # the body felt, the feeling formed, the acts chosen by it
                A = mind.act(ob, body.state(), body.age); n_calls += int(mind.call.sum())
                O, _, _, I, sense = pool.step(A, sense=True); ob2 = objects(O, lay)
                fs = np.array([i_.get("fractional_success", 0.0) for i_ in I], float)
                felt = body.step(M3.tip_obs(ob["tips"]), A, M3.tip_obs(ob2["tips"]), sense, fs.astype(np.float32),
                                 mind.think_now, call=mind.call)
                mind.observe(ob, A, ob2, felt=felt, sense=sense); ob = ob2
                continue
            O, _, _, I = pool.step(mind.act(ob)); ob = objects(O, lay)
            fs = np.array([i_.get("fractional_success", 0.0) for i_ in I], float)
            if gif is not None and (t % gif_every == 0 or t == a.ep - 1):         # (CW_GIF_DIR: every world's frame)
                from cw_rollouts import frames_of
                ph_ = np.asarray(mind.phase.cpu() if hasattr(mind.phase, "cpu") else mind.phase, float)
                dp_ = mind.plan.depth.cpu().numpy() if getattr(mind, "plan", None) is not None else np.zeros(a.final)
                for w_, fr in enumerate(frames_of(pool)):
                    gif[w_].append(gif_frame(fr, f"{a.tag.strip('_')} {pr} world {w_} t {t * 0.04:.1f}s", float(fs[w_]),
                                             ph_[w_], float(dp_[w_])))
            if steplog is not None and len(ob["movable"][0]) and len(ob["goal"][0]):   # each step, each world: the
                ph = np.asarray(mind.phase.cpu() if hasattr(mind.phase, "cpu") else mind.phase, float)   # phase, the
                d = np.linalg.norm(ob["movable"][:, 0, 3:6] - ob["goal"][:, 0, 3:6], axis=-1)   # success, the block's
                if slog == "2":
                    statics = statics or still_of(ob)
                    steplog.append(rich_row(mind, ob, ph, fs).round(4).tolist())
                else:
                    steplog.append(np.stack([ph, fs, ob["movable"][:, 0, 5], d], 1).round(4).tolist())   # height, distance
        if gif is not None:                         # (CW_GIF_DIR) one GIF per world, its last frame as a picture
            os.makedirs(gif_dir, exist_ok=True)
            for w_, frames in enumerate(gif):
                if frames:
                    path = os.path.join(gif_dir, f"{a.task}{a.tag}_{pr}_w{w_}.gif")
                    frames[0].save(path, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=True)
                    frames[-1].save(path.replace(".gif", "_end.png"))
        ev = Counter(e for w in range(a.final) for e in mind.events[w])
        res[pr] = dict(last=[float(x) for x in fs], first_try=[float(x) for x in mind.first_try],
                       lifted=[bool(x) for x in mind.lifted_once], attempts=[int(x) for x in mind.attempts],
                       max_rise=[float(x) for x in mind.max_rise], held_steps=[int(x) for x in mind.held_steps],
                       near_goal=[float(x) for x in mind.near_goal], events={k: int(v) for k, v in ev.items()})
        if ck:                                      # how often each act left the habit; what the body went through
            res[pr].update(departed=(mind.departed / max(mind.n_dec, 1)).mean(0).round(4).tolist(),
                           energy=[float(x) for x in body.e], wear=[float(x) for x in body.w.max(1)],
                           calls=n_calls, starved_steps=int(body.deaths))
        if a.gut:                                   # how many decisions the gut took alone; the worlds' first seed
            res[pr].update(fast=int(mind.n_fast), slow=int(mind.n_slow), lent=sum(bool(x) for x in mind.lent))
            if hasattr(mind, "motor"):                # the decisions the motor gut took alone (learned grips)
                res[pr]["motor_fast"] = int(mind.n_motor_fast)
        res[pr]["seed0"] = int(seeds[0])
        if steplog is not None:
            res[pr]["steps"] = steplog                    # (steps, worlds, [phase, success, block height, distance])
            if statics is not None:                       # (CW_STEP_LOG=2: steps, worlds, RICH; and each world's
                res[pr]["statics"] = statics              # block size, goal, goal size and goal yaw)
        if os.environ.get("CW_YAW_LOG", "0") == "1":     # (a diagnosis only, OBS 5.235: how each block ends turned
            yl = []                                       # against its goal, its top's symmetry counted)
            for w in range(a.final):
                gl_, mv = ob["goal"][w], ob["movable"][w]
                if not len(gl_) or not len(mv):
                    yl.append(None); continue
                k = int(np.argmin(np.linalg.norm(mv[:, 3:6] - gl_[0, 3:6], axis=-1)))
                gy, by = float(TK.yaw_of(gl_[0, 6:10])), float(TK.yaw_of(mv[k, 6:10])); sym = TK.top_symmetry(mv[k, 0:3])
                cover = lambda y: abs(np.cos(y)) + abs(np.sin(y))          # an axis-aligned box's width, per side
                yl.append(dict(goal=round(float(np.degrees(TK.turn_left(gy, 0.0, sym))), 1),
                               err=round(float(np.degrees(TK.turn_left(gy, by, sym))), 1),
                               cover=round(cover(by) / cover(gy), 3), dist=round(float(np.linalg.norm(mv[k, 3:6] - gl_[0, 3:6])), 4)))
            res[pr]["yaw"] = yl
        json.dump(res, open(out_f, "w"))
        ft = mind.first_try[mind.first_try >= 0]
        log(f"{a.task} think {pr:4s}: last fs {fs.mean():.3f} | lifted {mind.lifted_once.mean():.0%}, highest "
            f"{np.median(mind.max_rise) * 100:.1f} cm (median), held 3 cm up {np.median(mind.held_steps):.0f} steps, nearest the "
            f"goal {np.median(mind.near_goal) * 100:.1f} cm | first try met "
            f"{ft.mean() if len(ft) else float('nan'):.0%} of {len(ft)} | attempts {mind.attempts.mean():.1f} | {dict(ev)} | "
            + (f"the gut alone {mind.n_fast}/{mind.n_fast + mind.n_slow} | " if a.gut else "") +
            f"{time.time() - t0:.0f}s")
    pool.close()
    done = [p for p in res if p in T.PROTOCOLS or p in T.GOALS]
    log(f"{a.task} think: mean last fs {np.mean([np.mean(res[p]['last']) for p in done]):.3f} over {len(done)}")


if __name__ == "__main__":
    main()
