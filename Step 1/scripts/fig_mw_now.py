"""GIFs of MU as it is now (OBS 5.184-5.188): the goal hidden by Meta-World's meta-test protocol, nothing from the
simulator at test time (learned models, a depth view, touch), one life of the seeds battery.
  PYTHONPATH=. ~/.venvs/igen_mw/bin/python scripts/fig_mw_now.py ml45|insight|jump [out_dir]

  mu_now_ml45.gif     ML45's five test tasks, never seen: the first evaluation episode of goal 0 of each, after the
                      ten adaptation episodes (life 0; no task chosen, failures shown)
  mu_now_insight.gif  insight: a success felt by luck in adaptation, a cause tested and confirmed, then evaluation
  mu_now_jump.gif     the MU jump: stuck, MU re-describes what the goal is, and success comes in that episode
The green cross is the true goal, shown to the reader, never to MU; the red cross is where the reward MU felt says the
goal is (Feel.guess; once insight confirms a cause, MU acts on that instead, so it may succeed far from it). Each GIF is
made in two passes: one to find the episodes that tell the story, then the same meta-test again (it is deterministic)
rendering only those.
"""
from __future__ import annotations

import copy, os, pickle, sys, warnings

warnings.filterwarnings("ignore")
WHICH = sys.argv[1] if len(sys.argv) > 1 else "ml45"
if WHICH == "jump":
    os.environ["MU_JUMP"] = "1"                                   # (read when mw_mind is imported)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
import numpy as np                                                               # noqa: E402
import fig_mw_mind as FM                                                         # noqa: E402
from step1.external import mw_mind as MM                                         # noqa: E402
from step1.external.mw_feel import Feel                                          # noqa: E402
from step1.external.mw_pool import MWPool                                        # noqa: E402

FM.OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "..", "figures", "metaworld")
MINDS = os.path.join(HERE, "..", "results", "box_mw", "mw_seeds", "minds")
MODELS = os.path.join(HERE, "..", "results", "box_mw", "mw_learn")
EVERY = 5


def mind(name):
    from eval_mw_learned import load_models
    import torch
    torch.set_num_threads(1)
    t = pickle.load(open(os.path.join(MINDS, name), "rb"))
    m = MM.MWMind(copy.deepcopy(t[0]), copy.deepcopy(t[1]), valence="progress", felt_success=t[2])
    extra = t[3] if len(t) > 3 and isinstance(t[3], dict) else {}
    m.jumps = copy.deepcopy(extra.get("jumps")); m.models = load_models(MODELS)
    return m


def meta_test(m, task, seed, show=(), label=None):
    """Ten adaptation episodes with the reward felt, three evaluation episodes without; the episodes in `show` (0-9
    adaptation, 10-12 evaluation) rendered with what MU feels and believes. Returns (events per episode, frames)."""
    pool = MWPool(1, task, seed=seed, goal_hidden=True); pool.reset([seed]); pool.hold_task()
    u = pool.envs[0].unwrapped; cam = FM.Camera(u); feel = None; events, frames, raw = [], [], [None]
    title = f"{FM.short(task)}: goal hidden"
    for e in range(13):
        felt = e < 10
        O, _ = pool.reset([seed]); feel = feel or Feel(pool.layout.n_obj)
        line0 = label(e, feel) if label else (f"adaptation {e + 1} of 10" if felt else f"evaluation {e - 9} of 3: no reward")

        def watch(u_, what, e=e, felt=felt, line0=line0):
            if e not in show or (what["t"] % EVERY and not (what["won"] and not felt)):
                return
            img = cam(); g = feel.guess()
            img = FM.mark(img, FM.project(u_, FM.CAM, u_._target_pos, FM.PANEL), (40, 200, 60))
            if g is not None:
                img = FM.mark(img, FM.project(u_, FM.CAM, g[1], FM.PANEL), (230, 40, 40))
            r = f"reward felt {feel.R[-1]:.1f} (success feels like {m.felt_success:.0f})" if felt and feel.R else \
                "no reward felt"
            act = f"step {what['t']}: " + ("success" if what["won"] and not felt else what["verb"].replace("_", " "))
            raw[0] = img                                           # (the last image, uncaptioned)
            frames.append(FM.caption(img, title, [line0, r, act], True if (what["won"] and not felt) else None))
        out = m.live(pool, 0, feel, O[0], felt_reward=felt, watch=watch)
        ins = feel.insight; imp = getattr(feel, "impasse", None)
        events.append(dict(e=e, success=out["success"], felt=out.get("felt"), best=feel.ep_best if felt else None,
                           insight=None if ins is None else (list(ins.log), ins.confirmed),
                           jumps=None if imp is None else [tuple(j) for j in imp.log]))
        if e in show and frames:
            frames += [frames[-1]] * 6
    pool.close()
    meta_test.raw = raw[0]
    return events, frames


def ml45():
    import metaworld.env_dict as ED
    panels, n = [], 0
    for task in ED.ML45_V3["test"]:
        m = mind("all45_base_s0.pkl")
        ev, fr = meta_test(m, task, 0, show=(10,), label=lambda e, f: "never seen; after 10 adaptation episodes" if e < 10
                           else "evaluation: no reward, MU acts")
        ok = ev[10]["success"]; n += ok
        if not ok:
            fr += [FM.caption(meta_test.raw, f"{FM.short(task)}: goal hidden", ["evaluation: no reward, MU acts",
                                                                                "no reward felt", "no success in 500 steps"],
                              False)] * 8
        panels.append(fr); print(task, "evaluation 1:", "success" if ok else "no success", flush=True)
    note = np.full((FM.PANEL, FM.PANEL, 3), 255, np.uint8)
    from PIL import Image, ImageDraw
    txt = ("ML45's five test tasks:\nMU never played or practised\nin them. Goal 0 of each, its\nfirst evaluation "
           "episode after\nten adaptation episodes with\nthe reward (none chosen).\n\nOver five lives and 10 goals\n"
           "per task: 0.633 of evaluation\nepisodes (published meta-RL\nreaches about 0.40).\nBox-close: 0 in every life.\n"
           f"\nHere: {n} of 5.")
    im = Image.fromarray(note); ImageDraw.Draw(im).multiline_text((8, 8), txt, font=FM.font(12), fill=(20, 20, 20),
                                                                 spacing=2)
    panels.append([np.asarray(im)])
    FM.save(FM.grid(panels, 3), "mu_now_ml45")


def story(name, task, seed, pick):
    """A meta-test whose episodes `pick(events)` tells, rendered in sequence with their meaning in the first line."""
    m = mind(name); ev, _ = meta_test(m, task, seed)
    show, words = pick(ev)
    print(task, seed, "episodes shown:", show, flush=True)
    m = mind(name)
    _, fr = meta_test(m, task, seed, show=tuple(show), label=lambda e, f: words.get(e, f"adaptation {e + 1} of 10"))
    return fr, ev


CAUSE = {"try": "the same try again", "chain": "the same tries in order", "thing": "the thing where it was then",
         "all": "all moved things where they were", "hand": "the hand where it was"}


def insight():
    def pick(ev):
        first = next(e["e"] for e in ev[:10] if e["felt"])
        show, words, seen = [first], {first: f"adaptation {first + 1}: it felt like success (luck)"}, 0
        for e in ev[first + 1:10]:                         # each experiment, until the cause is confirmed
            log = e["insight"][0] if e["insight"] else []
            if len(log) > seen:
                cause, came = log[-1]; seen = len(log); show.append(e["e"])
                words[e["e"]] = f"adaptation {e['e'] + 1}: tests {CAUSE[cause[0]]}: " + \
                    ("it comes back" if came else "refuted" if came is False else "not done")
                if came:
                    break
        show.append(10); words[10] = "evaluation: no reward; it does what it understood"
        return show, words
    fr, ev = story("base_s0.pkl", "pick-place-wall-v3", 0, pick)
    FM.save(fr, "mu_now_insight"); print([(e["e"], e["success"], e["insight"]) for e in ev], flush=True)


def jump():
    def pick(ev):
        js = [j for j in (ev[9]["jumps"] or []) if j[1] not in ("continue",)]
        good = next((j for j in js if j[2] is not None and j[2] >= 0.999), None)
        je = good[0] if good else (js[0][0] if js else 5)
        stuck = max(je - 1, 0)
        return [stuck, je, 10], {stuck: f"adaptation {stuck + 1}: stuck (no progress)",
                                 je: f"adaptation {je + 1}: re-describes: '{good[1] if good else '?'}'",
                                 10: "evaluation: no reward; it does what worked"}
    fr, ev = story("jump_s0.pkl", "disassemble-v3", 2, pick)
    FM.save(fr, "mu_now_jump"); print([(e["e"], e["success"], e["jumps"]) for e in ev], flush=True)


if __name__ == "__main__":
    {"ml45": ml45, "insight": insight, "jump": jump}[WHICH]()
