"""MU v4's life (ADR-E53; Step 1/math/17_emotion_on_the_robot.md): a body it can lose, emotion grown from it, memory in
parallel, a parent who answers, and a world that shifts. MU is Dawit Chun's idea.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_life5.py --tasks pushing,picking --out results/cw_life5 \\
      --mind_pushing '{...}' --mind_picking '{...}' [--caregiver answer|never|none] [--invulnerable] [--fixed]
      [--calibrate] [--smoke]

Stages:
  1. babbling with the innate grasp reflex (and grip play, --grip_play), the first fit;
  2. curious play (pre-life motor development, as cw_life.py);
  3. practice: the LIFE. Every robot lives with a body (energy, wear, death; it carries over from round to round, and a
     dead robot's slot is reborn), emotion (Mind4's affect state, carried across rounds), memory of touches, the
     parent (feeds, soothes, or guides the hand through CausalWorld's grasp program, in learning only), and shifts
     of mass and friction in the middle of episodes. After each round: the world model, the body-sense model, the
     affect system (by gradient steps) and memory's doubt learn from everything so far;
  4. consolidation; everything is saved (model, affect, body sense, doubt, memory, the parent, the lives' records).
--fixed: every robot acts with MU v2.4's default mental acts (the comparison arm; also the calibration life).
--calibrate: report the body's statistics and the constants that meet math/17 §1's targets.
--smoke: 8 robots, short episodes, one round of each stage: a check that the life runs, before paying for it.
"""
from __future__ import annotations

import argparse, json, os, pickle, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu2 as M                                         # noqa: E402
from step1.external import cw_mu4 as M4                                        # noqa: E402
from step1.external.cw_mu import CPOS, CSIZE, dyn_state                        # noqa: E402
import cw_pilot as P                                                           # noqa: E402
from cw_run2 import episode, metrics, Experience, HandBabble, TRACK, TRAIN_SEED0   # noqa: E402
from cw_grip_play import grip_play                                             # noqa: E402

MASS_A, FRICTION_A = (0.015, 0.045), (0.3, 0.6)


def mem_key(mind, O):
    """The felt situation memory files a touch under: the world half of the felt context and the cube's size."""
    z = mind.z()[:, mind.m.dzb:].detach().cpu().numpy()
    return np.concatenate([z, 5 * (O[:, CSIZE][:, :1] / 0.065)], 1).astype(np.float32)   # size weighs like a felt dim


def live(pool, task, mind, body, rec, care, rng, names, seeds, ep_len, shift_p, guide_T=90, log=print, parent=None,
         away_p=0.0, on_step=None):
    """One episode of life for every robot of a pool. Returns fractional success (E, T), the experience for the world
    model, the senses for the body-sense model, and what happened. parent (M4.Parent, generation >= 1): a grown MU who
    watches, answers the child's looks with its own forecast, and guides with its own hand in both tasks.
    away_p: the chance, per robot and episode, that its parent is away (no answer); the child sees whether someone
    is there (OBS 5.124). With no parent at all (tests, tracking) no one is ever there.
    on_step(t, fs, mind, body): called after every step (rollout videos watch through it; nothing else changes).
    guide_T: how long a guided hand holds the child's. CausalWorld's grasp program, started at rest, grasps at step 37
    and lifts at step 67 (8-13 cm), so 90 steps take the hand through approach, grasp and lift (40 until OBS 5.130:
    the guided hand never lifted)."""
    E = len(pool); O = pool.protocol(task, names, seeds)
    S, A, S2, EFF, FRC = [], [], [], [], []
    F = np.zeros((E, ep_len), np.float32)
    fed = np.zeros(E, np.float32); soothe = np.zeros(E, int); guide = np.zeros(E, int)
    lo = max(1, ep_len // 5); hi = max(lo + 1, ep_len - ep_len // 5)            # a shift in the middle fifths
    shift_t = np.where(rng.uniform(size=E) < shift_p, rng.integers(lo, hi, E), -1)
    pend = []; touching = np.zeros(E, bool); ev_prev = np.zeros(E, np.int64)
    unfelt = np.zeros(E, bool)                   # a shift of physics not yet felt (it is felt at the next contact)
    if care is not None:                         # the parent's own hands: CausalWorld's program guides picking only
        care.guide_ok = task == "picking" or parent is not None
        care.context(task)                       # it knows the scene it is in, never the child's body (OBS 5.132)
    present = ((rng.uniform(0, 1, E) >= away_p) if (care is not None or parent is not None) else np.zeros(E, bool))
    mind.present = present.astype(np.float32)

    # a care's relief is what the care itself did to the child's body (math/10 §2; OBS 5.123): the drive a meal
    # removed at once, the drive soothing's extra healing removed, the drive the food eaten in the guided steps removed.
    # Not the child's drive some steps later, which mixes in its own decline and counts a death it could not prevent.
    extra_w = np.zeros((E, 3), np.float32); g_food = np.zeros(E, np.float32); rel = np.zeros((2, 4))

    def learn(k, age, r):
        care.learn(np.array([k]), np.array([age]), np.array([r])); rel[0, k] += r; rel[1, k] += 1
    x_prev = None; D_prev = wi_prev = act_prev = None
    st = dict(calls=0, care=np.zeros(4, int), deaths=0, shifts=int((shift_t >= 0).sum()), think=[], energy=[], wear=[],
              heard=0, unsettled=[], needy=np.zeros(2), sated=np.zeros(2), alone=np.zeros(2), alive_steps=0, needy_steps=0,
              away=float(1 - present.mean()))
    for t in range(ep_len):
        sh = np.nonzero(shift_t == t)[0]                                        # the world shifts under it
        if len(sh):
            d = [{"tool_block": {"mass": float(rng.uniform(*MASS_A))}, "floor_friction": float(rng.uniform(*FRICTION_A)),
                  "stage_friction": float(rng.uniform(*FRICTION_A))} for _ in sh]
            try:
                pool.intervene_subset(list(sh), d)
            except Exception as e:                                              # a refused intervention is not fatal
                log(f"shift refused: {e}")
        Am = mind.act(O, body.state(), body.age, touching)
        calls = mind.call & body.alive & (guide == 0)
        st["calls"] += int(calls.sum())
        if mind.decided[0]:                                                     # call rate by need, at decisions
            free = body.alive & (guide == 0)
            st["alone"] += [int((calls & ~present).sum()), int((free & ~present).sum())]
            free = free & present                                               # by need, where someone is there
            for k_, m_ in (("needy", body.e < 0.3), ("sated", body.e > 0.7)):
                st[k_] += [int((calls & free & m_).sum()), int((free & m_).sum())]
        st["alive_steps"] += int(body.alive.sum()); st["needy_steps"] += int((body.alive & (body.e < 0.3)).sum())
        c = care.respond(calls & present, body.age) if care is not None else np.zeros(E, np.int64)
        if task != "picking" and parent is None:
            c[c == 3] = 0                                                       # CausalWorld's program: picking only
        if care is not None:                                                    # a meal: it eats to its hunger
            fed[c == 1] = care.feed_amt * (1 - body.e[c == 1])
        for i in np.nonzero(c > 0)[0]:
            k = int(c[i]); st["care"][k] += 1
            if k == 1:
                e0, w0 = float(body.e[i]), body.w[i]
                learn(1, float(body.age[i]), float(M4.drive(e0, w0) - M4.drive(min(1.0, e0 + fed[i]), w0)))
            else:
                extra_w[i] = 0; g_food[i] = 0
                pend.append((i, k, float(body.age[i]), t, 50 if k == 2 else guide_T))
        soothe[c == 2] = 50
        start = c == 3; guide[start] = guide_T
        if x_prev is not None:                       # the input that chose these acts; an act under a guiding hand
            own = mind.decided & (guide == 0)            # did nothing, so it teaches no act effect (OBS 5.129);
            ex = getattr(mind, "exp", None)              # and of its own acts, the experiments alone teach (OBS 5.137)
            rec.add(x_prev, mind.acts, D_prev, wi_prev, act_prev, own, ev_prev,
                    experiments=None if ex is None else ex & own[:, None])
        if (guide > 0).any() and parent is not None:                            # the grown MU's own hand guides
            Ag = parent.guide(O, guide > 0, touching)
            Am[guide > 0] = Ag[guide > 0]
        elif (guide > 0).any():                                                 # the parent's hand guides
            if start.any():
                pool.call_all("scripted", ["reset" if s else None for s in start])
            out = pool.call_all("scripted", ["act" if g > 0 else None for g in guide])
            for i in np.nonzero(guide > 0)[0]:
                if out[i] is not None:
                    Am[i] = np.asarray(out[i][0], np.float32)
        Ax = body.execute(O, Am)
        O2, _, _, I, sense = pool.step(Ax, sense=True)
        fs = np.array([i["fractional_success"] for i in I], np.float32)
        felt = body.step(O, Ax, O2, sense, fs, mind.think, call=calls, fed=fed, soothe=np.where(soothe > 0, 3.0, 1.0))
        mind.guided_now = guide > 0                                             # whose hand held the cube this step
        msg = None
        if parent is not None:                                                  # it watches; a look is answered
            msg = parent.message(parent.watch(O, Ax, O2, sense, mem_key(parent.mind, O2), mind), calls & present)
            st["heard"] += int((msg > 0).sum())
        x = mind.observe(O, Ax, O2, felt=felt, sense=sense, mem_key=mem_key(mind, O2), parent_msg=msg)
        if on_step is not None:
            on_step(t, fs, mind, body)
        touching = (sense["tip_force_cube"] > 0.2).sum(1) >= 2
        died = np.nonzero(felt["died"])[0]
        if len(died):                                                           # a life ends: its last moment, drive 1
            only = np.zeros(E, bool); only[died] = True
            rec.add(x, mind.acts, np.ones(E, np.float32), felt["dw"].sum(1), only, np.zeros(E, bool))
            rec.death(died); st["deaths"] += len(died)
        x_prev, D_prev, wi_prev, act_prev = x, felt["D1"], felt["dw"].sum(1), body.alive.copy()
        ev_prev = np.zeros(E, np.int64); ev_prev[sh] |= 1                       # what happened this step
        unfelt[sh] = True
        felt_now = unfelt & (sense["tip_force_cube"] > 0.2).any(1)              # a changed world is felt on touch
        ev_prev[felt_now] |= 8; unfelt[felt_now] = False                        # (A3', OBS 5.129)
        for i in np.nonzero(getattr(mind, "dropped_now", np.zeros(E, bool)))[0]:   # a drop, dated when the touch ended
            lag = int(mind.drop_lag[i]) if hasattr(mind, "drop_lag") else 0
            if lag >= 1:
                rec.mark_back(i, lag, 2)
            else:
                ev_prev[i] |= 2
        ev_prev[c > 0] |= 4
        S.append(dyn_state(O)); A.append(Ax); S2.append(dyn_state(O2)); EFF.append(felt["effort"]); FRC.append(sense["tip_force"])
        F[:, t] = fs; st["think"].append(float(mind.think[body.alive].mean()) if body.alive.any() else 0.0)
        st["unsettled"].append(float(mind.unsettled[body.alive].mean()) if body.alive.any() else 0.0)
        extra_w += ((soothe > 0)[:, None] * body.p.eta * 2.0 * (felt["force"] <= body.p.contact_on)
                    * (felt["dw"] < 0)).astype(np.float32)                      # only healing that happened
        g_food += np.where(guide > 0, body.p.k_f * fs, 0.0).astype(np.float32)
        fed[:] = 0; soothe = np.maximum(soothe - 1, 0); guide = np.maximum(guide - 1, 0)
        keep = []
        for (i, k, age, t0, dur) in pend:                                       # soothing and guiding, when over
            if t - t0 + 1 >= dur:
                learn(k, age, care_relief(body, i, k, extra_w, g_food))
            else:
                keep.append((i, k, age, t0, dur))
        pend = keep
        O = O2
    if x_prev is not None:
        rec.add(x_prev, mind.acts, D_prev, wi_prev, act_prev, np.zeros(E, bool), ev_prev)
    for (i, k, age, t0, dur) in pend:
        learn(k, age, care_relief(body, i, k, extra_w, g_food))
    st["relief"] = (rel[0] / np.maximum(rel[1], 1)).round(4).tolist()                # what each kind of care did
    st["energy"] = float(body.e.mean()); st["wear"] = float(body.w.mean()); st["think"] = float(np.mean(st["think"]))
    st["F_last"] = float(F[:, -1].mean()); st["fs_mean"] = float(F.mean())        # food comes every step
    st["unsettled"] = float(np.mean(st["unsettled"]))
    st["effort"] = float(np.concatenate(EFF).sum(1).mean())
    st["call_needy"] = float(st["needy"][0] / max(st["needy"][1], 1)); st["call_sated"] = float(st["sated"][0] /
                                                                                              max(st["sated"][1], 1))
    st["call_alone"] = float(st["alone"][0] / max(st["alone"][1], 1))
    st["needy_frac"] = st["needy_steps"] / max(st["alive_steps"], 1)
    for k_ in ("needy", "sated", "alone", "alive_steps", "needy_steps"):
        del st[k_]
    exp = tuple(np.stack(x, 1) for x in (S, A, S2))                            # (E, T, ...)
    return F, exp, (np.concatenate(S), np.concatenate(A), np.concatenate(EFF), np.concatenate(FRC)), st


def care_relief(body, i, k, extra_w, g_food):
    """The drive that soothing's extra healing (k 2) or the food eaten while guided (k 3) removed from child i."""
    e, w = float(body.e[i]), body.w[i]
    if k == 2:
        return float(M4.drive(e, np.clip(w + extra_w[i], 0, 1)) - M4.drive(e, w))
    return float(M4.drive(max(0.0, e - float(g_food[i])), w) - M4.drive(e, w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="pushing,picking")
    ap.add_argument("--out", default="results/cw_life5")
    ap.add_argument("--workers", type=int, default=256)
    ap.add_argument("--explore", type=int, default=2)
    ap.add_argument("--grip_play", type=int, default=0)
    ap.add_argument("--play", type=int, default=3)
    ap.add_argument("--practice", type=int, default=6)
    ap.add_argument("--final_epochs", type=int, default=30)
    ap.add_argument("--ep", type=int, default=250, help="steps per episode")
    ap.add_argument("--affect_steps", type=int, default=1500)
    ap.add_argument("--caregiver", default="answer", choices=["answer", "never", "none"])
    ap.add_argument("--invulnerable", action="store_true")
    ap.add_argument("--fixed", action="store_true", help="MU v2.4's default mental acts for every robot")
    ap.add_argument("--shift_p", type=float, default=0.3, help="chance per episode of a mid-episode shift of physics")
    ap.add_argument("--away_p", type=float, default=0.3, help="chance per robot and episode that the parent is away")
    ap.add_argument("--body", default="{}", help="JSON: BodyParams overrides (the calibrated constants)")
    ap.add_argument("--body_task", default="{}", help="JSON: per-task overrides, e.g. each task's food rate k_f "
                    "(each task breaks even at its own success, OBS 5.118)")
    ap.add_argument("--lam_body", type=float, default=50.0)
    ap.add_argument("--parent", default="", help="a grown MU's life directory: it raises this generation (math/17 §4)")
    ap.add_argument("--track_every", type=int, default=3, help="practice rounds between tracking (generation 1: 1)")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--wandb", type=int, default=0,
                    help="a W&B run of its own (opt-in; the stage's wb_stream.py is its one run)")
    ap.add_argument("--reflex", type=float, default=0.05)
    ap.add_argument("--salience", type=float, default=0.5)
    ap.add_argument("--unroll", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--compile", default="default")
    ap.add_argument("--q_exp_young", type=float, default=None,
                    help="a newborn's chance that a mental act is an experiment, decaying to 0.1 with age (OBS 5.149)")
    ap.add_argument("--affect_eff_kc", type=float, default=0.0,
                    help="> 0: a call's certain cost counted exactly in emotion's act values (OBS 5.145)")
    ap.add_argument("--affect_nc", type=int, default=1,
                    help="context inputs of emotion's act values: 1 = whether someone is there (OBS 5.142); 0 = before")
    for t in ("pushing", "picking"):
        ap.add_argument(f"--mind_{t}", default="{}")
    a = ap.parse_args()
    if a.smoke:
        a.workers, a.explore, a.play, a.practice, a.final_epochs, a.ep, a.affect_steps = 8, 1, 1, 2, 1, 40, 50
    os.makedirs(a.out, exist_ok=True)
    tasks = a.tasks.split(","); W = a.workers
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(*x):
        line = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    wb = wandb_init(a, f"cw_mu4_life_{os.path.basename(a.out.rstrip('/'))}", [os.path.join(a.out, "log.txt")], log)
    MK = {t: json.loads(getattr(a, f"mind_{t}") or "{}") for t in tasks}
    bp = M4.BodyParams(**json.loads(a.body))
    bps = {t: M4.BodyParams(**{**json.loads(a.body), **json.loads(a.body_task).get(t, {})}) for t in tasks}
    m = M.BodyWorld(dz=M.DZ, split=True).to(dev)
    X = Experience(dev, M.DZ)
    pools = {t: CWPool(W, {"task_generator_id": t}, P.WORLD) for t in tasks}
    ntr = min(len(TRACK), W) if a.smoke else len(TRACK)
    tracks = {t: CWPool(ntr, {"task_generator_id": t}, P.WORLD) for t in tasks}
    seed_ctr = [TRAIN_SEED0 + 5_000_000]
    log(f"MU v4 life: tasks {tasks}, {W} robots each, parent {a.caregiver}, invulnerable {a.invulnerable}, fixed "
        f"{a.fixed}, bodies " + "; ".join(f"{t} {bps[t]}" for t in tasks))

    def names_seeds():
        s = list(range(seed_ctr[0], seed_ctr[0] + W)); seed_ctr[0] += W
        return ["P10" if i % 2 else "P10d" for i in range(W)], s

    def learn_world(seed, epochs=12):
        M.train(m, X.Z, X.D(), dev, epochs=epochs, log=log, seed=seed, salience=a.salience, unroll=a.unroll)

    t0 = time.time()                                                          # 1. babbling, grip play, first fit
    for _ in range(a.explore):
        for t in tasks:
            n, s = names_seeds(); hb = HandBabble(W, rng, reflex=a.reflex, careful=3); hb.pool = pools[t]
            _, d = episode(pools[t], n, s, hb, record=True, bench=t); X.add(d)
    if a.grip_play and "picking" in tasks:
        for _ in range(a.grip_play):
            n, s = names_seeds(); d, k = grip_play(pools["picking"], n, s, rng); X.add(d)
    log(f"babbled {len(X)} transitions in {time.time() - t0:.0f}s")
    M.train(m, X.Z, X.D(), dev, epochs=30 if not a.smoke else 1, fresh=True, log=log, seed=a.seed)
    for r in range(a.play):                                                   # 2. curious play (pre-life)
        for t in tasks:
            mi = M.Mind(m, dev, W, feel=True, emotion=False, compile=a.compile or None,
                        **{**MK[t], "N": 200, "iters": 3, "elite": 20}); n, s = names_seeds()
            _, d = episode(pools[t], n, s, lambda O: mi.act(O, play=True, noise=0.003, rng=rng), mi.observe,
                           record=True, bench=t)
            X.add(d)
        learn_world(a.seed + 1 + r)

    # 3. the life
    affect = M4.Affect(nc=a.affect_nc, eff_kc=a.affect_eff_kc).to(dev); bsense = M4.BodySense().to(dev); doubt = M4.Doubt(affect.dh + 8).to(dev)
    memory = M4.TouchMemory(dk=5, radius=2.0)        # broad felt kinds (OBS 5.119: keys spread ~1 per dim)
    care = None if a.caregiver == "none" else M4.Caregiver(never=(a.caregiver == "never"), rng=rng)
    bodies = {t: M4.Body(W, bps[t], invulnerable=a.invulnerable) for t in tasks}
    recs = {t: M4.LifeRecorder(W) for t in tasks}
    carry = {t: affect.init_state(W, dev) for t in tasks}
    SENSE = {"S": [], "A": [], "EFF": [], "FRC": []}; hist = []; doubt_all = []
    par = load_parent(a.parent, dev) if a.parent else None

    def parent_for(t, r):
        """The grown MU, fresh each episode (its view of the children starts anew), its memory its own and growing."""
        if par is None:
            return None
        pbp = M4.BodyParams(**par["ck"].get("body_task", {}).get(t, par["ck"]["body"]))
        pm = M4.Mind4(par["m"], dev, W, affect=par["affect"], bodysense=par["bsense"], memory=par["memory"],
                      doubt=par["doubt"], body_p=pbp, lam_body=par["ck"].get("lam_body", a.lam_body),
                      compile=a.compile or None, seed=a.seed + 500 + r, explore=False,
                      **{**MK[t], "N": 250, "iters": 3, "elite": 25})
        return M4.Parent(pm, pbp)

    def track(stage):
        """Progress: MU v4 on the tracking worlds, a standard body, no learning, no parent, no shifts."""
        for t in tasks:
            tb = M4.Body(ntr, bps[t], invulnerable=a.invulnerable); tb.standard()
            mi = M4.Mind4(m, dev, ntr, affect=affect, bodysense=bsense, memory=memory, doubt=doubt, body_p=bps[t],
                          fixed=a.fixed, lam_body=a.lam_body, compile=a.compile or None, seed=a.seed, explore=False,
                          **{**MK[t], "N": 250, "iters": 3, "elite": 25})
            F, _, _, st = live(tracks[t], t, mi, tb, M4.LifeRecorder(ntr), None, rng, [n for n, _ in TRACK[:ntr]],
                               [s_ for _, s_ in TRACK[:ntr]], a.ep, 0.0, log=log)
            hist.append(dict(stage=stage, task=t, track_last=float(F[:, -1].mean()), think=st["think"]))
            wb_log(wb, {f"{t}/track_last": hist[-1]["track_last"], f"{t}/track_think": st["think"]})
            log(f"[{stage}] {t:8s} tracking: last fs {F[:, -1].mean():.3f} (>0.9: {(F[:, -1] > 0.9).mean():.2f}) | "
                f"think {st['think']:.2f}")
    for r in range(a.practice):
        for t in tasks:
            mind = M4.Mind4(m, dev, W, affect=affect, bodysense=bsense if r > 0 else None, memory=memory, doubt=doubt,
                            body_p=bps[t], fixed=a.fixed, lam_body=a.lam_body, compile=a.compile or None, seed=a.seed + r,
                            q_exp_young=a.q_exp_young,
                            **{**MK[t], "N": 250, "iters": 3, "elite": 25})
            mind.h, mind.zs = carry[t]                                           # emotion carries across rounds
            n, s = names_seeds()
            F, d, sen, st = live(pools[t], t, mind, bodies[t], recs[t], care, rng, n, s, a.ep, a.shift_p, log=log,
                                 parent=parent_for(t, r), away_p=a.away_p if care is not None else 0.0)
            X.add(d)
            for k, v in zip(("S", "A", "EFF", "FRC"), sen):
                SENSE[k].append(v)
            reborn = bodies[t].between_episodes()
            h, zs = mind.h.clone(), mind.zs.clone()
            if reborn.any():
                rb = torch.as_tensor(np.nonzero(reborn)[0], device=dev); h[rb] = 0; zs[rb] = 0
            carry[t] = (h, zs)
            doubt_all.extend(getattr(mind, "doubt_data", []))
            st.update(task=t, round=r + 1, lives=bodies[t].lives, mem_kinds=len(memory.protos), mem_events=memory.events)
            hist.append({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in st.items()})
            wb_log(wb, {f"{t}/{k}": float(st[k]) for k in ("F_last", "fs_mean", "energy", "needy_frac", "wear",
                                                         "deaths", "effort", "think", "calls", "call_needy",
                                                         "call_sated", "call_alone", "away", "heard")} | {f"{t}/care_{n}": int(st["care"][i]) for i, n in
                                                                      enumerate(M4.Caregiver.KINDS)})
            log(f"[life {r + 1}] {t:8s} last fs {st['F_last']:.3f} (mean {st['fs_mean']:.3f}) | energy {st['energy']:.2f} "
                f"(needy {st['needy_frac']:.0%}) wear {st['wear']:.3f} deaths {st['deaths']} | effort {st['effort']:.2f} "
                f"think {st['think']:.2f} (plan unsettled {st['unsettled']:.3f}) | calls {st['calls']} (rate needy {st['call_needy']:.2f}, sated "
                f"{st['call_sated']:.2f}, alone {st['call_alone']:.2f}) care {st['care'].tolist()} | "
                f"shifts {st['shifts']} | memory {len(memory.protos)} kinds, {memory.events} touches" +
                (f" | heard the parent {st['heard']}" if par is not None else ""))
            if doubt_all:                                                       # emotion -> memory, on all touches
                HZ = np.stack([h_ for h_, _ in doubt_all]); ch = np.array([c_ for _, c_ in doubt_all])
                M4.fit_doubt(doubt.cpu(), HZ, ch); doubt.to(dev)
        learn_world(a.seed + 100 + r)
        S_, A_, E_, F_ = (np.concatenate(SENSE[k]) for k in ("S", "A", "EFF", "FRC"))
        M4.train_bodysense(bsense, S_, A_, E_, F_, dev, steps=1000 if not a.smoke else 50, log=log)
        segs = [sg for t in tasks for sg in recs[t].segments()]
        M4.train_affect(affect, segs, dev, steps=a.affect_steps, log=log, seed=a.seed + r)
        if (r + 1) % a.track_every == 0 or a.smoke:
            track(f"life {r + 1}")
        json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
        wb_save(wb, [os.path.join(a.out, "history.json")])
    if a.final_epochs:                                                        # 4. consolidation
        M.train(m, X.Z, X.D(), dev, epochs=a.final_epochs, log=log, seed=a.seed + 999, salience=a.salience,
                unroll=a.unroll)
        segs = [sg for t in tasks for sg in recs[t].segments()]
        M4.train_affect(affect, segs, dev, steps=2 * a.affect_steps, log=log, seed=a.seed + 999)
        track("consolidated")
        json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
        wb_save(wb, [os.path.join(a.out, "history.json")])
    torch.save({"model": m.state_dict(), "dz": M.DZ, "split": True, "world_h": 512, "world_layers": 4,
                "Z": X.Z.detach().cpu()[:X.n_ep]}, os.path.join(a.out, "model.pt"))
    torch.save({"affect": affect.state_dict(), "fitted": affect.fitted, "affect_nc": affect.nc, "affect_eff_kc": affect.eff_kc,
                "bodysense": bsense.state_dict(),
                "doubt": doubt.state_dict(), "body": vars(bp), "body_task": {t: vars(bps[t]) for t in tasks},
                "lam_body": a.lam_body, "parent": a.parent}, os.path.join(a.out, "mind4.pt"))
    pickle.dump({"memory": memory, "caregiver": care}, open(os.path.join(a.out, "memory_caregiver.pkl"), "wb"))
    segs = [sg for t in tasks for sg in recs[t].segments()]
    np.savez_compressed(os.path.join(a.out, "lives.npz"), **{f"{k}_{i}": sg[k] for i, sg in enumerate(segs)
                                                           for k in ("x", "a", "D", "wi", "dec", "ev", "xm")},
                        dead=np.array([sg["dead"] for sg in segs]))
    if a.calibrate:
        calibrate(SENSE, hist, bp, log)
    for p_ in list(pools.values()) + list(tracks.values()):
        p_.close()
    log("life lived; everything saved")
    wb_save(wb, [os.path.join(a.out, f) for f in ("history.json", "log.txt")])
    if wb is not None:
        wb.finish()


def wandb_init(a, name, live_files, log):
    """W&B for every run (results leave the box as they are made); logging never stops a run."""
    if not getattr(a, "wandb", 0):
        return None
    try:
        import wandb, yaml
        cfg = yaml.safe_load(open("configs/step1.yaml")).get("wandb", {})
        wb = wandb.init(project=cfg.get("project", "igen-emergent-step1"), entity=cfg.get("entity"),
                        name=f"{name}_{time.strftime('%m%d_%H%M')}", job_type="causalworld", config=vars(a))
        wb_save(wb, live_files)
        return wb
    except Exception as e:
        log("wandb off:", type(e).__name__, e)
        return None


def wb_log(wb, d):
    if wb is not None:
        try:
            wb.log(d)
        except Exception:
            pass


def wb_save(wb, files):
    """Upload files now and again whenever they change."""
    if wb is not None:
        for f in files:
            try:
                if os.path.exists(f):
                    wb.save(os.path.abspath(f), base_path=os.path.dirname(os.path.abspath(f)), policy="live")
            except Exception:
                pass


def load_parent(life, dev):
    """A grown MU from its life directory: world model, emotion, body sense, doubt and memory (its own copy)."""
    ck = torch.load(os.path.join(life, "mind4.pt"), map_location=dev)
    affect = M4.load_affect(ck, dev)
    bsense = M4.BodySense().to(dev); bsense.load_state_dict(ck["bodysense"])
    doubt = M4.Doubt(affect.dh + 8).to(dev); doubt.load_state_dict(ck["doubt"])
    memory = pickle.load(open(os.path.join(life, "memory_caregiver.pkl"), "rb"))["memory"]
    return dict(m=M.load_model(os.path.join(life, "model.pt"), dev), ck=ck, affect=affect, bsense=bsense, doubt=doubt,
                memory=memory)


def calibrate(SENSE, hist, bp, log):
    """math/17 §1: the constants that meet the targets, from a life lived at the default mental acts."""
    eff = np.concatenate(SENSE["EFF"]).sum(1); frc = np.concatenate(SENSE["FRC"])
    contact = frc.max(1) > bp.contact_on
    e_mean, e_push = float(eff.mean()), float(eff[contact].mean()) if contact.any() else float(eff.mean())
    fs = np.mean([h["F_last"] for h in hist])
    grip = frc[frc > 1.0]
    phi = float(np.median(grip)) if len(grip) else bp.phi_comfort
    delta0 = 1.0 / (4 * 250)                                                   # an idle MU starves in ~4 episodes
    k_m = delta0 / max(e_mean, 1e-9)                                           # effort costs as much as the basal drain
    k_t = k_m * e_push                                                         # default thinking ~ a push
    k_f = (delta0 + k_m * e_mean + k_t * 1.0) / max(fs, 1e-3)                  # break even at the life's success rate
    k_w = 0.1 / (250 * 0.5)                                                    # 0.1 wear per episode held at 1.5 x comfort
    sug = dict(delta0=delta0, k_m=k_m, k_t=k_t, k_f=k_f, phi_comfort=phi, phi_ref=phi, k_w=k_w)
    log("CALIBRATION: effort mean {:.3f}, while touching {:.3f}; fractional success {:.3f}; grip force median {:.2f} N; "
        "deaths {}".format(e_mean, e_push, fs, phi, sum(h["deaths"] for h in hist)))
    log("CALIBRATION suggested --body '" + json.dumps({k: float(f"{v:.6g}") for k, v in sug.items()}) + "'")


if __name__ == "__main__":
    main()
