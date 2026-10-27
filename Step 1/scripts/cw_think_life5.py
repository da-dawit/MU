"""MU-3's life (ADR-E57; cw_mind3): the thinking mind with MU v4's body, emotion and mental acts lives through
CausalWorld's tasks, so that its emotion learns, from MU-3's own experiments, what each act does to its body.
MU is Dawit Chun's idea.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_think_life5.py --out results/cw_think_life5 \\
      [--tasks pushing,picking,pick_and_place,stacking2] [--workers 64] [--rounds 6] [--hold_i 0.3] [--smoke]

The life:
- Every robot slot of every task keeps its body across episodes: energy and wear. A death ends a life, and the slot
  is reborn with a newborn body and feeling. The feeling (the affect state) also carries across episodes.
- Each round, each task: one episode of the task's own length (EPISODE) for every robot, on fresh worlds of CausalWorld's
  P10 (every factor varies, within space A), with and without the robot's default body ("P10d"). Seeds come from
  7,000,000 (never a test seed). In 30% of episodes the blocks' mass and the frictions shift midway (space A).
- Mental acts are chosen every 10 steps: the habit until emotion's first fit, then emotion's own. Each act is an
  experiment with chance q (MU v4's: 0.2 before the first fit, then 0.1). Experiments are flagged, so only they teach
  what an act does (OBS 5.137).
- A parent answers calls: it feeds or soothes, and never guides, so every grip is the child's own. It is away 30% of
  the time.
- Food: each task feeds k_f a step at full success. The first round is lived at the habit (emotion is not fitted yet;
  only its experiments depart from it). It sets each task's k_f so that this newborn way of living breaks even there,
  and the comfortable grip force to MU-3's own median grip. This is math/17 §1's rule, the same for every task; the
  other constants are MU v4's calibrated ones.
- After each round the affect system learns from every life so far.

At the end, a committee of 5 bootstrap refits of its heads is pooled (OBS 5.148). It is saved with the life's mean
feeling (for the z_mean lesion) and the life's bodies in mind3.pt; the lives go in lives.npz. Tests:
cw_think_test5.py --mind3 <out>.

**The life with the gut** (`--mind gut`; cw_gut, the ideas that pay on Meta-World). MU-3 lives the same worlds, with
no body and no emotion fitted:
- every try becomes a story and felt instances, in one memory for the whole life;
- the parent is a grown MU (`--parent <its life>`). When a try goes badly the child calls; the parent shows its good
  stories of the task (the first time) and shares its felt instances near the options the child had. It is there for
  every call (`--away_p` 0, as on Meta-World).
- The life's mind is saved after every round (gut_mind.pkl, with felt_memory.pkl beside it). Tests:
  cw_think_test5.py --gut <out> (frozen; --lesion gut).
- `--grip learned` (stage 2, cw_motor): grips learned by felt trial and error, with no designed clip. First
  `--grip_play` rounds of play in `--play_tasks`, every grip babbled; then the rounds, grips chosen by the motor gut
  (or thought through where it is unsure), every try felt. A parent that learned its grips also shows how. The
  default, `--grip designed`, is stage 1 exactly.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_think_life5.py --mind gut --out <life> --plays <play dir> \\
      --model <models>/objworld.pt --hand <models>/hand.pt --seed <s> --world_seed0 <seed> [--parent <grown life>]

Each life has its own seeds (`--seed`: the choices' variation, shifts, presence; `--world_seed0`: its worlds, CausalWorld
protocol seeds from there on, never a test seed). Five lives, five seeds, as on Meta-World.
"""
from __future__ import annotations

import argparse, copy, json, os, pickle, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_mind3 as M3                                       # noqa: E402
from step1.external import cw_mu4 as M4                                         # noqa: E402
from step1.external.cw_objects import objects                                   # noqa: E402
from cw_think_test5 import EPISODE, felt_memory                                 # noqa: E402

MASS_A, FRICTION_A = (0.015, 0.045), (0.3, 0.6)                                 # CausalWorld's space A
LIFE_SEED0 = 7_000_000                                                          # (7,000,000-7,999,999: lives' worlds)
BODY = dict(delta0=0.001, k_m=0.000665, k_t=0.0001, k_c=0.03, phi_comfort=1.67, phi_ref=1.67)   # MU v4's (OBS 5.118)
FOOD0 = {"pushing": 0.0044, "picking": 0.0093, "pick_and_place": 0.018, "stacking2": 0.039}
# the first round's food, by the same break-even rule from MU-3 v7's success (OBS 5.155): (delta0 + k_m x MU v4's
# effort 1.7) / (0.6 x its last fractional success); the first round's own numbers then set it


def live(pool, lay, task, mind, body, rec, care, rng, names, seeds, ep_len, shift_p=0.3, away_p=0.3, log=print):
    """One episode of life for every robot of a pool: MU-3 thinks and acts, its body feels, the parent answers, the
    world may shift; every step goes into the life record rec. Returns fractional success (E, T) and what happened."""
    E = len(pool); O = pool.protocol(task, names, seeds); ob = objects(O, lay)
    mind.reset(ob)
    present = (rng.uniform(0, 1, E) >= away_p) if care is not None else np.zeros(E, bool)
    mind.present = present.astype(np.float32)
    if care is not None:
        care.context(task)
    lo = max(1, ep_len // 5); hi = max(lo + 1, ep_len - ep_len // 5)            # a shift in the middle fifths
    shift_t = np.where(rng.uniform(size=E) < shift_p, rng.integers(lo, hi, E), -1)
    fed = np.zeros(E, np.float32); soothe = np.zeros(E, int); pend = []; extra_w = np.zeros((E, 3), np.float32)
    rel = np.zeros((2, 4)); unfelt = np.zeros(E, bool); ev_prev = np.zeros(E, np.int64)
    x_prev = D_prev = wi_prev = act_prev = None
    F = np.zeros((E, ep_len), np.float32); EFF, GRIP, THINK = [], [], []
    st = dict(calls=0, care=np.zeros(4, int), deaths=0, shifts=int((shift_t >= 0).sum()), refused=0)

    def learn(k, age, r):
        care.learn(np.array([k]), np.array([age]), np.array([r])); rel[0, k] += r; rel[1, k] += 1
    for t in range(ep_len):
        sh = np.nonzero(shift_t == t)[0]                                        # the world shifts under it
        if len(sh):
            d = [{**{n: {"mass": float(rng.uniform(*MASS_A))} for n in ob["movable_names"]},
                  "floor_friction": float(rng.uniform(*FRICTION_A)), "stage_friction": float(rng.uniform(*FRICTION_A))}
                 for _ in sh]
            try:
                okk, _ = pool.intervene_subset(list(sh), d); st["refused"] += int((~np.asarray(okk, bool)).sum())
            except Exception as e:                                              # a refused intervention is not fatal
                log(f"shift refused: {e}")
        A = mind.act(ob, body.state(), body.age)
        calls = mind.call & body.alive
        st["calls"] += int(calls.sum())
        c = care.respond(calls & present, body.age) if care is not None else np.zeros(E, np.int64)
        c[c == 3] = 0                                                           # it never guides
        if care is not None:
            fed[c == 1] = care.feed_amt * (1 - body.e[c == 1])                  # a meal: it eats to its hunger
        for i in np.nonzero(c > 0)[0]:
            k = int(c[i]); st["care"][k] += 1
            if k == 1:                                                          # its relief: the drive the meal took
                e0, w0 = float(body.e[i]), body.w[i]
                learn(1, float(body.age[i]), float(M4.drive(e0, w0) - M4.drive(min(1.0, e0 + fed[i]), w0)))
            else:
                extra_w[i] = 0; pend.append((i, float(body.age[i]), t))
        soothe[c == 2] = 50
        if x_prev is not None:                       # the input that chose these acts; only experiments teach
            rec.add(x_prev, mind.acts, D_prev, wi_prev, act_prev, mind.decided, ev_prev,
                    experiments=mind.exp & mind.decided[:, None])
        Ax = body.execute(M3.tip_obs(ob["tips"]), A)
        O2, _, _, I, sense = pool.step(Ax, sense=True); ob2 = objects(O2, lay)
        fs = np.array([i_.get("fractional_success", 0.0) for i_ in I], np.float32)
        felt = body.step(M3.tip_obs(ob["tips"]), Ax, M3.tip_obs(ob2["tips"]), sense, fs, mind.think_now, call=calls,
                         fed=fed, soothe=np.where(soothe > 0, 3.0, 1.0).astype(np.float32))
        x = mind.observe(ob, Ax, ob2, felt=felt, sense=sense)
        died = np.nonzero(felt["died"])[0]
        if len(died):                                                           # a life ends: its last moment, drive 1
            only = np.zeros(E, bool); only[died] = True
            rec.add(x, mind.acts, np.ones(E, np.float32), felt["dw"].sum(1), only, np.zeros(E, bool))
            rec.death(died); st["deaths"] += len(died)
        x_prev, D_prev, wi_prev, act_prev = x, felt["D1"], felt["dw"].sum(1), body.alive.copy()
        ev_prev = np.zeros(E, np.int64); ev_prev[sh] |= 1; unfelt[sh] = True     # what happened this step: a shift,
        now = unfelt & (sense["tip_force_cube"] > 0.2).any(1); ev_prev[now] |= 8; unfelt[now] = False   # felt on touch,
        ev_prev[x[:, M3.X_EXTRA + 7 + M3.EVENTS.index("drop")] > 0] |= 2        # a drop, a care received
        ev_prev[c > 0] |= 4
        F[:, t] = fs; EFF.append(felt["effort"].sum(1)); THINK.append(mind.think_now)
        g = sense["tip_force_cube"]; GRIP.append(g[g > 1.0])
        extra_w += ((soothe > 0)[:, None] * body.p.eta * 2.0 * (felt["force"] <= body.p.contact_on)
                    * (felt["dw"] < 0)).astype(np.float32)                      # only healing that happened
        fed[:] = 0; soothe = np.maximum(soothe - 1, 0)
        keep = []
        for (i, age, t0) in pend:                                               # soothing, when over: its relief
            if t - t0 + 1 >= 50:
                e, w = float(body.e[i]), body.w[i]
                learn(2, age, float(M4.drive(e, np.clip(w + extra_w[i], 0, 1)) - M4.drive(e, w)))
            else:
                keep.append((i, age, t0))
        pend = keep
        ob = ob2
    if x_prev is not None:
        rec.add(x_prev, mind.acts, D_prev, wi_prev, act_prev, np.zeros(E, bool), ev_prev)
    ev = {k: sum(e_.count(k) for e_ in mind.events) for k in ("lift-off", "slip", "tilt", "drop", "stuck", "persist", "jump")}
    st.update(F_last=float(F[:, -1].mean()), fs_mean=float(F.mean()), effort=float(np.concatenate(EFF).mean()),
              think=float(np.concatenate(THINK).mean()), energy=float(body.e.mean()), wear=float(body.w.mean()),
              grip=np.concatenate(GRIP), relief=(rel[0] / np.maximum(rel[1], 1)).round(4).tolist(), events=ev,
              departed=(mind.departed / max(mind.n_dec, 1)).mean(0).round(3).tolist(), care=st["care"].tolist())
    return F, st


def calibrate(stats, bps, log):
    """math/17 §1, the same rule for every task: food so the habit breaks even, comfort at MU-3's median grip."""
    grip = np.concatenate([s["grip"] for s in stats.values()])
    phi = float(np.median(grip)) if len(grip) > 100 else BODY["phi_comfort"]
    for t, s in stats.items():
        p = bps[t]
        p.k_f = float((p.delta0 + p.k_m * s["effort"] + p.k_t * s["think"]) / max(s["fs_mean"], 0.02))
        p.phi_comfort = p.phi_ref = phi
        log(f"calibrated {t}: habit's fractional success {s['fs_mean']:.3f} a step, effort {s['effort']:.2f}, "
            f"thought {s['think']:.4f} -> food k_f {p.k_f:.5f}; comfortable grip {phi:.2f} N (median of "
            f"{len(grip)} grips over 1 N)")


def committee(affect, segs, dev, k=5, steps=1500, seed=0, log=print):
    """k bootstrap refits of the heads (the feeling as it grew), pooled into one affect's ensemble (OBS 5.148)."""
    refits = []
    for j in range(k):
        a = copy.deepcopy(affect)
        M4.train_affect(a, segs, dev, steps=steps, seed=seed + 1000 + j, heads_only=True, boot=True, log=log)
        refits.append(a)
    return M4.pool_affects(refits)


def save_mind(path, affect, pooled, z_ref, bps, a):
    torch.save({"affect": pooled.state_dict(), "affect_heads": pooled.heads, "affect_single": affect.state_dict(),
                "affect_single_heads": affect.heads, "affect_nx": affect.gru.input_size, "affect_nc": affect.nc,
                "affect_eff_kc": affect.eff_kc, "fitted": affect.fitted, "z_ref": np.asarray(z_ref, np.float32),
                "body_task": {t: vars(p) for t, p in bps.items()}, "hold_i": a.hold_i, "tilt_grip": a.tilt_grip,
                "args": vars(a)}, path)


def save_lives(path, segs):
    np.savez_compressed(path, **{f"{k}_{i}": sg[k] for i, sg in enumerate(segs) for k in ("x", "a", "D", "wi", "dec", "ev", "xm")},
                        dead=np.array([sg["dead"] for sg in segs]))


# ------------------------------------------------------------------------------------- the life with the gut (cw_gut)
def shift_world(pool, ob, sh, rng, st, log):
    """The world shifts under robots sh: the blocks' mass and the frictions drawn anew within space A."""
    d = [{**{n: {"mass": float(rng.uniform(*MASS_A))} for n in ob["movable_names"]},
          "floor_friction": float(rng.uniform(*FRICTION_A)), "stage_friction": float(rng.uniform(*FRICTION_A))}
         for _ in sh]
    try:
        okk, _ = pool.intervene_subset(list(sh), d); st["refused"] += int((~np.asarray(okk, bool)).sum())
    except Exception as e:                                                      # a refused intervention is not fatal
        log(f"shift refused: {e}")


def live_gut(pool, lay, task, mind, rng, names, seeds, ep_len, shift_p=0.3, away_p=0.0, log=print):
    """One episode of the life with the gut for every robot of a pool: MU-3 thinks and acts, every try becomes a story
    and felt instances, a try that went badly calls the parent (who answers if it has one and is there), the world may
    shift. Returns fractional success (E, T) and what happened."""
    E = len(pool); O = pool.protocol(task, names, seeds); ob = objects(O, lay)
    mind.reset(ob); mind.present = rng.uniform(0, 1, E) >= away_p
    lo = max(1, ep_len // 5); hi = max(lo + 1, ep_len - ep_len // 5)            # a shift in the middle fifths
    shift_t = np.where(rng.uniform(size=E) < shift_p, rng.integers(lo, hi, E), -1)
    F = np.zeros((E, ep_len), np.float32); st = dict(shifts=int((shift_t >= 0).sum()), refused=0)
    c0 = (mind.n_calls, mind.n_answered, mind.n_shown, mind.n_shared)
    for t in range(ep_len):
        sh = np.nonzero(shift_t == t)[0]
        if len(sh):
            shift_world(pool, ob, sh, rng, st, log)
        O2, _, _, I = pool.step(mind.act(ob)); ob = objects(O2, lay)
        F[:, t] = [i_.get("fractional_success", 0.0) for i_ in I]
    mind.finish(ob)                                                             # the last tries are stories too
    ev = {k: sum(e_.count(k) for e_ in mind.events) for k in ("lift-off", "slip", "tilt", "drop", "stuck", "dread")}
    dec = max(mind.n_fast + mind.n_slow, 1)
    st.update(F_last=float(F[:, -1].mean()), fs_mean=float(F.mean()), attempts=float(mind.attempts.mean()),
              fast=round(mind.n_fast / dec, 3), events=ev,
              **{k: int(v - v0) for k, v, v0 in zip(("calls", "answered", "shown", "shared"),
                                                     (mind.n_calls, mind.n_answered, mind.n_shown, mind.n_shared), c0)})
    return F, st


def lifetime_gut(pools, lays, tasks, wm, hand, memory, out, rounds, W, seed, world_seed0, parent=None, hold_i=0.0,
                 tilt_grip=False, shift_p=0.3, away_p=0.0, ep_len=None, dev="cpu", log=print, report=None, info=None,
                 grip="designed", grip_play=0, play_tasks=("pushing", "picking")):
    """MU-3's life with the gut: `rounds` rounds of one episode per task for W robots, on fresh space-A worlds (P10 and
    P10d) from world_seed0 on; one story memory and one gut for the whole life, saved after every round with its
    history (out/gut_mind.pkl, out/history.json). parent: a cw_gut.LifeParent (cw_motor.GripParent with learned
    grips). Returns (history, stories, gut).

    grip "learned" (cw_motor): MU-3 grips as its motor gut has learned. First `grip_play` rounds of play, one episode
    per play task, every grip babbled; then the rounds, grips chosen; every try felt; the motor gut saved with the
    mind. "designed": MU-3's designed grip, exactly as before."""
    from step1.external import cw_gut as CG
    from step1.external import mu_gut as MG
    from step1.external import mu_story as MS
    rng = np.random.default_rng(seed)
    stories, gut = MS.StoryMemory(), MG.Gut()
    motor = None
    if grip == "learned":
        from step1.external import cw_motor as CM
        motor = CM.GripMotor()
    hist, seed_ctr, t0 = [], [world_seed0], time.time()
    stages = ([("play", r, list(play_tasks)) for r in range(grip_play)] if motor is not None else []) + \
        [("life", r, tasks) for r in range(rounds)]
    for stage, r, ts in stages:
        for ti, t in enumerate(ts):
            kw = dict(stories=stories, gut=gut, task=t, parent=parent, device=dev, hold_i=hold_i, tilt_grip=tilt_grip,
                      rng=np.random.default_rng(seed + 100 * r + ti + (50 if stage == "play" else 0)))
            mind = (CM.GripMind(wm, hand, memory, W, motor=motor, playing=stage == "play", **kw) if motor is not None
                    else CG.GutMind(wm, hand, memory, W, **kw))
            s = list(range(seed_ctr[0], seed_ctr[0] + W)); seed_ctr[0] += W
            names = ["P10" if i % 2 else "P10d" for i in range(W)]
            F, st = live_gut(pools[t], lays[t], t, mind, rng, names, s, ep_len or EPISODE.get(t, 250), shift_p,
                             away_p, log)
            row = dict(st, task=t, round=r + 1, stories=len(stories), gut=len(gut), seed0=s[0])
            if motor is not None:                                       # how the grips went, and what was shown how
                row.update(stage=stage, felt=mind.n_felt, grip_v=round(float(np.mean(mind.felt_v)), 3) if mind.felt_v
                           else 0.0, motor_fast=mind.n_motor_fast, how=mind.n_how, motor=len(motor))
            hist.append(row)
            if report is not None:
                report(row)
            log(f"[{'play' if stage == 'play' else 'life'} {r + 1}] {t:15s} last fs {st['F_last']:.3f} (mean "
                f"{st['fs_mean']:.3f}) | attempts {st['attempts']:.1f}, the gut alone {st['fast']:.0%} | {len(stories)} "
                f"stories, {len(gut)} felt instances | calls {st['calls']}" + (f", answered {st['answered']} (shown "
                f"{st['shown']}, shared {st['shared']}{', shown how ' + str(row['how']) if motor is not None else ''})"
                if parent is not None else "") + (f" | grips felt {row['felt']} (mean {row['grip_v']:+.2f}), the motor "
                f"gut alone {row['motor_fast']}, {len(motor)} grips remembered" if motor is not None else "")
                + f" | events {st['events']} | shifts {st['shifts']} ({st['refused']} refused) | {time.time() - t0:.0f}s")
        json.dump(hist, open(os.path.join(out, "history.json"), "w"), indent=1)
        extra = dict(grip=grip, grip_play=grip_play, play_tasks=list(play_tasks)) if motor is not None else {}
        CG.save_mind(os.path.join(out, "gut_mind.pkl"), stories, gut, motor=motor, rounds=r + 1, tasks=list(tasks), W=W,
                     seed=seed, world_seed0=world_seed0, hold_i=hold_i, tilt_grip=bool(tilt_grip), **extra, **(info or {}))
    return hist, stories, gut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="pushing,picking,pick_and_place,stacking2")
    ap.add_argument("--out", default="results/cw_think_life5")
    ap.add_argument("--model", default="results/cw_objects5/objworld7.pt")
    ap.add_argument("--hand", default="results/cw_objects5/hand7.pt")
    ap.add_argument("--plays", default="results/cw_objects5/play1,results/cw_objects5/play2")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--affect_steps", type=int, default=1500)
    ap.add_argument("--committee", type=int, default=5)
    ap.add_argument("--q_exp", type=float, default=0.1)
    ap.add_argument("--q_exp_young", type=float, default=None, help="a newborn's chance of an experiment (OBS 5.149)")
    ap.add_argument("--shift_p", type=float, default=0.3)
    ap.add_argument("--away_p", type=float, default=None, help="how often the parent is away (default 0.3; gut: 0)")
    ap.add_argument("--caregiver", default="answer", choices=["answer", "none"])
    ap.add_argument("--hold_i", type=float, default=0.0, help="the felt weight's rate (cw_think; 0: MU-3 v8)")
    ap.add_argument("--tilt_grip", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--world_seed0", type=int, default=LIFE_SEED0, help="the life's first world seed (each life its own)")
    ap.add_argument("--mind", default="mind3", choices=["mind3", "gut"],
                    help="mind3: the body and emotion (cw_mind3); gut: stories, the gut and the parent (cw_gut)")
    ap.add_argument("--parent", default="", help="gut: a grown MU's life directory (gut_mind.pkl) that raises this child")
    ap.add_argument("--grip", default="designed", choices=["designed", "learned"],
                    help="gut: MU-3's designed grip (stage 1, unchanged) or grips learned by felt trial and error (cw_motor)")
    ap.add_argument("--grip_play", type=int, default=1, help="learned: rounds of play first, every grip babbled")
    ap.add_argument("--play_tasks", default="pushing,picking", help="learned: the tasks played in")
    ap.add_argument("--wandb", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="8 robots, 40-step episodes, 2 rounds: a check that it runs")
    a = ap.parse_args()
    if a.away_p is None:
        a.away_p = 0.3 if a.mind == "mind3" else 0.0
    if a.smoke:
        a.workers, a.rounds, a.affect_steps, a.committee = 8, 2, 50, 2
    torch.set_num_threads(int(os.environ.get("MU3_THREADS", "4")))
    os.makedirs(a.out, exist_ok=True)
    from step1.external.cw_client import CWPool
    import cw_pilot as P
    import cw_objplan_test5 as T
    from cw_life5 import wandb_init, wb_log, wb_save
    tasks = a.tasks.split(","); W = a.workers
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(*x):
        line = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(line, flush=True); logf.write(line + "\n"); logf.flush()
    wb = wandb_init(a, f"cw_think_life_{os.path.basename(a.out.rstrip('/'))}", [os.path.join(a.out, "log.txt")], log)
    memory = felt_memory(a.plays, log)
    pickle.dump(memory, open(os.path.join(a.out, "felt_memory.pkl"), "wb"))   # the memory it lived with
    wm, hand = T.load_model(a.model, dev), T.load_hand(a.hand, dev)
    pools = {t: CWPool(W, {"task_generator_id": t}, P.WORLD) for t in tasks}
    lays = {t: pools[t].describe() for t in tasks}
    if a.mind == "gut":                                                         # the life with the gut (cw_gut)
        from step1.external import cw_gut as CG
        parent = None
        if a.parent:
            pf = os.path.join(a.parent, "gut_mind.pkl"); ps, pg, pinfo = CG.load_mind(pf); pm = CG.load_motor(pf)
            if pm is not None:                                                  # a parent who learned its grips
                from step1.external import cw_motor as CM                       # also shows how
                parent = CM.GripParent(ps, pg, pm)
            else:
                parent = CG.LifeParent(ps, pg)
            log(f"the parent: {a.parent} ({len(ps)} stories, {len(pg)} felt instances"
                + (f", {len(pm)} felt grips" if pm is not None else "") + f"; {pinfo.get('rounds')} rounds)")
        play_tasks = [t for t in a.play_tasks.split(",") if t]
        if a.grip == "learned" and not set(play_tasks) <= set(tasks):
            raise SystemExit(f"--play_tasks {play_tasks} must be among --tasks {tasks}")
        log(f"MU-3's life with the gut: tasks {tasks}, {W} robots each, {a.rounds} rounds, seed {a.seed}, worlds from "
            f"{a.world_seed0}, hold_i {a.hold_i}, tilt_grip {a.tilt_grip}, shifts {a.shift_p}, the parent "
            f"{'away ' + str(a.away_p) if parent is not None else 'none'}; {len(memory)} felt lifts from play; grip "
            f"{a.grip}" + (f" ({a.grip_play} rounds of play in {play_tasks} first)" if a.grip == "learned" else ""))
        lifetime_gut(pools, lays, tasks, wm, hand, memory, a.out, a.rounds, W, a.seed, a.world_seed0, parent=parent,
                     hold_i=a.hold_i, tilt_grip=bool(a.tilt_grip), shift_p=a.shift_p, away_p=a.away_p,
                     ep_len=40 if a.smoke else None, dev=dev, log=log, info=dict(parent=a.parent, plays=a.plays,
                                                                                 model=a.model, hand=a.hand),
                     grip=a.grip, grip_play=a.grip_play if a.grip == "learned" else 0, play_tasks=play_tasks,
                     report=lambda row: wb_log(wb, {f"{row['task']}/{k}": float(row[k]) for k in
                                                    ("F_last", "fs_mean", "attempts", "fast", "calls", "stories", "gut")}))
        for p_ in pools.values():
            p_.close()
        log("life lived; gut_mind.pkl, felt_memory.pkl, history.json saved")
        wb_save(wb, [os.path.join(a.out, f) for f in ("history.json", "log.txt", "gut_mind.pkl")])
        if wb is not None:
            wb.finish()
        return
    bps = {t: M4.BodyParams(**{**BODY, "k_f": FOOD0.get(t, 0.01)}) for t in tasks}
    bodies = {t: M4.Body(W, bps[t]) for t in tasks}
    recs = {t: M4.LifeRecorder(W) for t in tasks}
    affect = M4.Affect(nx=M3.NX3, nc=1, eff_kc=BODY["k_c"]).to(dev)
    care = M4.Caregiver(rng=rng, guide_ok=False) if a.caregiver == "answer" else None
    carry = {t: None for t in tasks}; hist = []; seed_ctr = [a.world_seed0]; z_sum, z_n = 0.0, 0
    log(f"MU-3 life: tasks {tasks}, {W} robots each, {a.rounds} rounds, parent {a.caregiver}, hold_i {a.hold_i}, "
        f"tilt_grip {a.tilt_grip}; {len(memory)} felt lifts from play; bodies " + "; ".join(f"{t} {bps[t]}" for t in tasks))
    t0 = time.time()
    for r in range(a.rounds):
        stats = {}
        for ti, t in enumerate(tasks):
            mind = M3.Mind3(wm, hand, memory, W, affect=affect, device=dev, explore=True, q_exp=a.q_exp,
                            q_exp_young=a.q_exp_young, safe=None, seed=a.seed + 100 * r + ti, hold_i=a.hold_i,
                            tilt_grip=bool(a.tilt_grip))
            if carry[t] is not None:                                            # the feeling carries on
                mind.h, mind.zs, mind.zv = carry[t]
            s = list(range(seed_ctr[0], seed_ctr[0] + W)); seed_ctr[0] += W
            names = ["P10" if i % 2 else "P10d" for i in range(W)]
            ep = 40 if a.smoke else EPISODE.get(t, 250)
            F, st = live(pools[t], lays[t], t, mind, bodies[t], recs[t], care, rng, names, s, ep, a.shift_p,
                         a.away_p if care is not None else 0.0, log=log)
            stats[t] = st
            reborn = np.nonzero(bodies[t].between_episodes())[0]
            mind.new_life(reborn)
            carry[t] = (mind.h, mind.zs, mind.zv)
            z_sum = z_sum + mind.z_sum.cpu().numpy(); z_n += mind.z_n
            row = {k: v for k, v in st.items() if k != "grip"}; row.update(task=t, round=r + 1, lives=bodies[t].lives)
            hist.append(row)
            wb_log(wb, {f"{t}/{k}": float(st[k]) for k in ("F_last", "fs_mean", "energy", "wear", "deaths", "effort",
                                                         "think", "calls")})
            log(f"[life {r + 1}] {t:15s} last fs {st['F_last']:.3f} (mean {st['fs_mean']:.3f}) | energy {st['energy']:.2f} "
                f"wear {st['wear']:.3f} deaths {st['deaths']} | effort {st['effort']:.2f} think {st['think']:.4f} | calls "
                f"{st['calls']} care {st['care']} | left the habit {st['departed']} | events {st['events']} | "
                f"shifts {st['shifts']} ({st['refused']} refused) | {time.time() - t0:.0f}s")
        if r == 0:
            calibrate(stats, bps, log)
        segs = [sg for t in tasks for sg in recs[t].segments()]
        M4.train_affect(affect, segs, dev, steps=a.affect_steps, log=log, seed=a.seed + r)
        json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
        save_mind(os.path.join(a.out, "mind3.pt"), affect, affect, z_sum / max(z_n, 1), bps, a)
        wb_save(wb, [os.path.join(a.out, f) for f in ("history.json", "log.txt")])
    segs = [sg for t in tasks for sg in recs[t].segments()]
    M4.train_affect(affect, segs, dev, steps=2 * a.affect_steps, log=log, seed=a.seed + 999)     # consolidation
    pooled = committee(affect, segs, dev, k=a.committee, steps=a.affect_steps, seed=a.seed, log=log)
    save_mind(os.path.join(a.out, "mind3.pt"), affect, pooled, z_sum / max(z_n, 1), bps, a)
    save_lives(os.path.join(a.out, "lives.npz"), segs)
    for p_ in pools.values():
        p_.close()
    log(f"life lived ({len(segs)} lives, {sum(len(s_['D']) for s_ in segs)} steps); mind3.pt, lives.npz saved")
    wb_save(wb, [os.path.join(a.out, f) for f in ("history.json", "log.txt", "mind3.pt")])
    if wb is not None:
        wb.finish()


if __name__ == "__main__":
    main()
