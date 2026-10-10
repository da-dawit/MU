"""MU v2 on CausalWorld pushing (OBS 5.85; ADR-E52): explore, play, practice, then CausalWorld's own protocols P0-P11.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_run2.py [--out results/cw_mu2] [--final 200] [--ablate 200]

Learning happens only in space A: every training episode is CausalWorld's fully random space-A protocol (P10) with seeds
never used in testing (the paper's "full randomization" curriculum). Testing: each protocol of
benchmarks.PUSHING_BENCHMARK run by CausalWorld's own protocol code, `--final` episodes each, numpy-seeded 10_000*i + j so
every agent meets the same worlds. Scores: CausalWorld's three metrics (last fractional success, full and last
integrated fractional success, the last one with the library's indexing).
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external.cw_client import CWPool                                   # noqa: E402
from step1.external import cw_mu as M1                                         # noqa: E402
from step1.external import cw_mu2 as M                                         # noqa: E402
import cw_pilot as P                                                           # noqa: E402

EP = 250
PROTOCOLS = [f"P{i}" for i in range(12)]
TRAIN_SEED0 = 1_000_000
TRACK = ([("P10", 500_000 + i) for i in range(32)] + [("P10d", 500_100 + i) for i in range(32)]   # random body | own body
         + [("P0", 0)] * 16)


def metrics(F):
    """CausalWorld's metrics per episode from the per-step fractional success F (E, EP)."""
    return {"last": F[:, -1], "full": F.mean(1), "last_int": (F[:, 0] + F[:, -19:].sum(1)) / 20}


def episode(pool, names, seeds, policy, observe=None, record=False, bench="pushing"):
    O = pool.protocol(bench, names, seeds)
    F = np.zeros((len(pool), EP), np.float32); S, A, S2 = [], [], []
    for t in range(EP):
        act = policy(O)
        O2, _, _, I = pool.step(act)
        F[:, t] = [i["fractional_success"] for i in I]
        if observe is not None:
            observe(O, act, O2)
        if record:
            S.append(M1.dyn_state(O)); A.append(act.astype(np.float32)); S2.append(M1.dyn_state(O2))
        O = O2
    return F, ((np.stack(S, 1), np.stack(A, 1), np.stack(S2, 1)) if record else None)


class HandBabble:
    """Motor babbling as a hand (OBS 5.92): a smooth random walk over the synergies (shared translation, twist, squeeze,
    small per-finger corrections), with the fingertips drawn to gather around the cube. Squeezing while rising, the
    infant's way to a first lift, is one simple motion here instead of a rare coincidence of nine."""

    def __init__(self, E, rng, keep=0.9, reflex=0.0, careful=False):
        self.p = np.zeros((E, 14), np.float32); self.rng, self.keep = rng, keep
        self.sd = np.array(M.SYN_STD, np.float32)
        self.reflex = reflex                     # chance per step, once gathered, that the grasp reflex fires
        self.careful = careful                   # a careful reflex (OBS 5.103): always some squeeze, a longer close, a
        self.close_t, self.end_t = (18, 70) if careful else (12, 35)   # slow rise (fast rises slip)
        self.phase = np.zeros(E, int); self.t = np.zeros(E, int)
        self.depth = np.zeros(E, np.float32); self.rise = np.zeros(E, np.float32)

    def __call__(self, O):
        self.p = self.keep * self.p + np.sqrt(1 - self.keep ** 2) * self.rng.normal(0, 1, self.p.shape).astype(np.float32) * self.sd
        s = torch.as_tensor(M1.dyn_state(O)); mv = M.synergy_moves(s, torch.as_tensor(self.p)).numpy()
        tips = O[:, M1.TIP].reshape(-1, 3, 3); cube = O[:, M1.CPOS]; h = O[:, M1.CSIZE][:, 0] / 2
        far = np.linalg.norm(tips - cube[:, None], axis=-1, keepdims=True) > 0.06          # gather around the cube
        pull = np.clip((cube[:, None] - tips) * 0.3, -M1.STEP_MAX, M1.STEP_MAX)
        mv = np.where(far, pull, mv.reshape(-1, 3, 3))
        if self.reflex > 0 and self.careful == 2:  # the encircling grasp (CausalWorld's own grasp program, as a reflex)
            return self._encircle(O, mv, tips, cube, h)
        if self.reflex > 0 and self.careful == 3:  # CausalWorld's own grasp program run in the simulator (OBS 5.105)
            return self._library(O, mv, tips, cube)
        if self.reflex > 0:                      # the grasp reflex (an infant's palmar grasp): close on the sides, rise
            gathered = ~far[:, :, 0].any(1)
            fire = (self.phase == 0) & gathered & (self.rng.uniform(0, 1, len(O)) < self.reflex)
            self.phase[fire] = 1; self.t[fire] = 0
            lo_d, hi_d, lo_r, hi_r = (0.002, 0.012, 0.002, 0.006) if self.careful else (-0.004, 0.01, 0.004, 0.012)
            self.depth[fire] = self.rng.uniform(lo_d, hi_d, int(fire.sum()))             # how firmly (m past the faces)
            self.rise[fire] = self.rng.uniform(lo_r, hi_r, int(fire.sum()))              # how fast it lifts (m per step)
            on = self.phase > 0
            if on.any():
                if self.careful:                 # an opposing grasp: face centres, an opposite pair + one more
                    side = M.face_grasp(s, torch.as_tensor(self.depth)).numpy().copy()
                else:
                    rel = tips - cube[:, None]; flat = rel.copy(); flat[..., 2] = 0
                    u = flat / np.maximum(np.linalg.norm(flat, axis=-1, keepdims=True), 1e-3)
                    side = cube[:, None] + u * (h - self.depth)[:, None, None]; side[..., 2] = cube[:, None, 2]
                side[..., 2] += np.where(self.phase == 2, self.rise * np.maximum(self.t - self.close_t, 0), 0)[:, None]
                close = np.clip(side - tips, -M1.STEP_MAX, M1.STEP_MAX)
                mv = np.where(on[:, None, None], close, mv)
                self.t[on] += 1
                self.phase[on & (self.t >= self.close_t)] = 2                              # closed: now rise
                done = on & (self.t >= self.end_t); self.phase[done] = 0
        return np.clip(O[:, M1.TIP] + mv.reshape(-1, 9), M1.LOW, M1.HIGH).astype(np.float32)


def _encircle_targets(cube, h, theta, radius, z):
    """Three fingertip targets on a circle about the cube: one at theta, two opposite it 144 degrees apart (an
    opposing grip whatever the cube's turn), at height z. cube (E, 3), theta/radius/z (E,) -> (E, 3, 3)."""
    ang = theta[:, None] + np.array([np.pi / 2, 3 * np.pi / 2 + 0.4 * np.pi, 3 * np.pi / 2 - 0.4 * np.pi])[None]
    return np.stack([cube[:, None, 0] + radius[:, None] * np.cos(ang), cube[:, None, 1] + radius[:, None] * np.sin(ang),
                     np.broadcast_to(z[:, None], ang.shape)], -1)


def _encircle(self, O, mv, tips, cube, h):
    """careful == 2 (OBS 5.103): the grasp program of CausalWorld's own GraspingPolicy as an innate reflex. Above the
    cube with the fingers open (5 cm out); down to just above the floor; close to 1.35 cm inside the faces (a firm
    grip low on the cube); rise slowly. Squeeze depth and rise speed vary from grasp to grasp."""
    E = len(O); gathered = ~(np.linalg.norm(tips - cube[:, None], axis=-1) > 0.08).any(1)
    fire = (self.phase == 0) & gathered & (self.rng.uniform(0, 1, E) < self.reflex)
    if fire.any():
        k = int(fire.sum()); self.phase[fire] = 1; self.t[fire] = 0
        self.depth[fire] = self.rng.uniform(0.008, 0.016, k); self.rise[fire] = self.rng.uniform(0.002, 0.006, k)
        rel = tips[fire].mean(1) - cube[fire]                                  # turn the grip to the fingers' side
        self.theta = getattr(self, "theta", np.zeros(E)); self.gc = getattr(self, "gc", np.zeros((E, 3)))
        best = np.zeros(k)
        for j, i in enumerate(np.nonzero(fire)[0]):                            # the turn with the least travel
            cands = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            cost = [np.linalg.norm(_encircle_targets(cube[i:i + 1], np.array([0.05]), np.array([c]), np.array([0.05]),
                                                     np.array([0.1]))[0] - tips[i], axis=-1).sum() for c in cands]
            best[j] = cands[int(np.argmin(cost))]
        self.theta[fire] = best; self.gc[fire] = cube[fire]
    on = self.phase > 0
    if on.any():
        t = self.t; theta = getattr(self, "theta", np.zeros(E)); gc = getattr(self, "gc", cube)
        open_r, low = np.full(E, 0.05), np.full(E, 0.012)
        r = np.where(t < 20, open_r, np.maximum(h - self.depth, 0.005))
        z = np.where(t < 10, cube[:, 2] + h + 0.03, np.where(t < 28, low, low + self.rise * np.maximum(t - 28, 0)))
        tgt = _encircle_targets(gc, h, theta, r, z)
        close = np.clip(tgt - tips, -M1.STEP_MAX, M1.STEP_MAX)
        mv = np.where(on[:, None, None], close, mv)
        self.t[on] += 1
        done = on & (self.t >= 80); self.phase[done] = 0
    return np.clip(O[:, M1.TIP] + mv.reshape(-1, 9), M1.LOW, M1.HIGH).astype(np.float32)


HandBabble._encircle = _encircle


def _library(self, O, mv, tips, cube):
    """careful == 3: the reflex is CausalWorld's own scripted grasp program (GraspingPolicy, its speeds scaled to this
    control rate), run inside each simulator; only its approach, grasp and lift (phases 0-2): babbling has no goal, so
    the reflex ends when the program would turn toward the goal (phase 3) or after 120 steps."""
    E = len(O); gathered = ~(np.linalg.norm(tips - cube[:, None], axis=-1) > 0.10).any(1)
    fire = (self.phase == 0) & gathered & (self.rng.uniform(0, 1, E) < self.reflex)
    args = [None] * E
    for i in np.nonzero(fire)[0]:
        args[i] = "reset"
    if fire.any():
        self.pool.call_all("scripted", args); self.phase[fire] = 1; self.t[fire] = 0
    on = self.phase > 0
    if on.any():
        out = self.pool.call_all("scripted", ["act" if o else None for o in on])
        self.lib_phase = getattr(self, "lib_phase", np.zeros(E, int)); self.lib_phase[~on] = -1
        for i in np.nonzero(on)[0]:
            a, ph = out[i]; self.lib_phase[i] = ph
            mv[i] = np.asarray(a, np.float32).reshape(3, 3) - tips[i]       # unclipped: the program's own timing
            self.t[i] += 1
            if ph >= 3 or self.t[i] >= 120:
                self.phase[i] = 0
    return np.clip(O[:, M1.TIP] + mv.reshape(-1, 9), M1.LOW, M1.HIGH).astype(np.float32)


HandBabble._library = _library


class Experience:
    def __init__(self, dev, dz):
        self.S, self.A, self.S2, self.EP = [], [], [], []
        self.n_ep, self.dev, self.dz = 0, dev, dz
        self.Z = torch.nn.Parameter(torch.zeros(1024, max(dz, 1), device=dev))

    def add(self, data):
        S, A, S2 = data; E, T = S.shape[:2]
        self.S.append(S.reshape(E * T, -1)); self.A.append(A.reshape(E * T, -1)); self.S2.append(S2.reshape(E * T, -1))
        self.EP.append(np.repeat(np.arange(self.n_ep, self.n_ep + E), T)); self.n_ep += E
        if self.n_ep > len(self.Z):                                           # grow the felt-context table
            Z = torch.zeros(2 * self.n_ep, self.Z.shape[1], device=self.dev); Z[:len(self.Z)] = self.Z.data
            self.Z = torch.nn.Parameter(Z)

    def D(self):
        return {"S": np.concatenate(self.S), "A": np.concatenate(self.A), "S2": np.concatenate(self.S2),
                "EP": np.concatenate(self.EP)}

    def __len__(self):
        return sum(len(s) for s in self.S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/cw_mu2")
    ap.add_argument("--workers", type=int, default=256)
    ap.add_argument("--explore", type=int, default=2, help="episodes of random exploration per worker")
    ap.add_argument("--play", type=int, default=3, help="rounds of curious play")
    ap.add_argument("--practice", type=int, default=4, help="rounds of practice by imagination")
    ap.add_argument("--final", type=int, default=200, help="episodes per protocol, full MU")
    ap.add_argument("--ablate", type=int, default=100, help="episodes per protocol, each lesion (0 = none; paired with the first of MU's)")
    ap.add_argument("--dz", type=int, default=M.DZ)
    ap.add_argument("--split", type=int, default=0, help="felt context split into body and world halves")
    ap.add_argument("--task", default="pushing", help="CausalWorld task: pushing | picking (same observation layout)")
    ap.add_argument("--salience", type=float, default=0.0, help="emotional salience in consolidation (0 = off)")
    ap.add_argument("--unroll", type=int, default=0, help="also train on k-step imagined rollouts (0 = off)")
    ap.add_argument("--eval_only", type=int, default=0, help="skip learning: test the model saved in --out")
    ap.add_argument("--babble", default="points", help="exploration: points (fingertips to random points) | hand (synergies)")
    ap.add_argument("--mind", default="{}", help="JSON keyword arguments for every Mind (e.g. synergy, H, aim)")
    ap.add_argument("--reflex", type=float, default=0.0, help="hand babbling: chance per step of the grasp reflex")
    ap.add_argument("--careful", type=int, default=0, help="the careful grasp reflex (always a squeeze, slow rise)")
    ap.add_argument("--arms", default="", help="comma-separated arm names to test (default: all)")
    ap.add_argument("--learn_only", type=int, default=0, help="stop after learning (model.pt, history, experience)")
    ap.add_argument("--resume", type=int, default=0, help="test: skip the protocols already in protocols.json")
    ap.add_argument("--parent", default="", help="a grown MU's model.pt: it sets up the child's practice worlds (OBS 5.98)")
    ap.add_argument("--parent_mind", default="{}", help="JSON: how the parent acts")
    ap.add_argument("--parent_k", type=int, default=8, help="draws per practice world the parent chooses among")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb", type=int, default=1)
    ap.add_argument("--compile", default="default", help="torch.compile mode for imagination ('' = eager)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(*x):
        line = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    wb = None
    if a.wandb:
        try:
            import wandb, yaml
            cfg = yaml.safe_load(open("configs/step1.yaml")).get("wandb", {})
            wb = wandb.init(project=cfg.get("project", "igen-emergent-step1"), entity=cfg.get("entity"),
                            name=f"cw_mu2_{time.strftime('%m%d_%H%M')}", job_type="causalworld", config=vars(a))
        except Exception as e:                                               # never let logging stop a run
            log("wandb off:", type(e).__name__, e); wb = None

    m = M.BodyWorld(dz=a.dz, split=bool(a.split)).to(dev); X = Experience(dev, a.dz)
    MK = json.loads(a.mind)

    def mind_for(E, **kw):                                                   # every Mind gets the run's options
        return M.Mind(m, dev, E, compile=a.compile or None, **{**MK, **kw})       # an arm's own settings win
    TASK = {"task_generator_id": a.task}
    if a.eval_only:                                                          # the test alone, on the saved model
        ck = torch.load(os.path.join(a.out, "model.pt"), map_location=dev); m.load_state_dict(ck["model"])
        log("evaluating the saved model", os.path.join(a.out, "model.pt"))
    else:
        pool = CWPool(a.workers, TASK, P.WORLD); track_pool = CWPool(len(TRACK), TASK, P.WORLD)
        log(f"{a.workers} + {len(TRACK)} simulators; device {dev}")
        seed_ctr = [TRAIN_SEED0]

        def train_names():
            """Space-A worlds: half fully random (P10, including the fingers' link masses), half the same with the robot's
            own default body ("P10d"): ten of the twelve test protocols use the default fingers (OBS 5.87)."""
            s = list(range(seed_ctr[0], seed_ctr[0] + a.workers)); seed_ctr[0] += a.workers
            return ["P10" if i % 2 else "P10d" for i in range(a.workers)], s

        def make_parent(pool):
            """A grown MU (another life's model) lives a batch of space-A worlds; from its own successes it learns
            what makes a world hard (OBS 5.98)."""
            from step1.external.cw_parent import Parent, world_features
            ckp = torch.load(a.parent, map_location=dev)
            pm = M.BodyWorld(dz=ckp.get("dz", M.DZ), split=bool(ckp.get("split", False))).to(dev); pm.load_state_dict(ckp["model"])
            pmind = M.Mind(pm, dev, a.workers, compile=a.compile or None, **json.loads(a.parent_mind))
            n, sd = ["P10" if i % 2 else "P10d" for i in range(a.workers)], list(range(4_000_000, 4_000_000 + a.workers))
            O0 = pool.protocol(a.task, n, sd)
            F, _ = episode(pool, n, sd, lambda O: pmind.act(O), pmind.observe, bench=a.task)
            feats = world_features(O0, np.array([x.endswith("d") for x in n]))
            par = Parent(feats, (F[:, -1] > 0.5).astype(float))
            log(f"the parent lived {a.workers} worlds (last fs {F[:, -1].mean():.3f}); its sense of difficulty: "
                + ", ".join(f"{k} {w:+.2f}" for k, w in zip(["travel", "height", "turn", "size", "own body", "bias"], par.w)))
            del pm, pmind
            return par

        def parent_chooses(pool, par, names, seeds):
            """For every robot, `parent_k` draws of its practice world; the parent picks one (it sees only the world)."""
            from step1.external.cw_parent import world_features
            K = a.parent_k
            alts = [(names, seeds)] + [(names, [x + 7_000_000 * k for x in seeds]) for k in range(1, K)]
            feats = []
            for nk, sk in alts:
                Ok = pool.protocol(a.task, nk, sk); feats.append(world_features(Ok, np.array([x.endswith("d") for x in nk])))
            pick = par.choose(np.stack(feats, 1))
            return names, [alts[k][1][i] for i, k in enumerate(pick)]

        hist = []

        def track(stage):
            mind = mind_for(len(TRACK), feel=True, emotion=True)
            F, _ = episode(track_pool, [n for n, _ in TRACK], [s for _, s in TRACK], lambda O: mind.act(O), mind.observe, bench=a.task)
            r = metrics(F); rand, own, p0 = slice(0, 32), slice(32, 64), slice(64, None)
            row = dict(stage=stage, data=len(X), episodes=X.n_ep, track_last=float(r["last"][:64].mean()),
                       track_solved=float((r["last"][:64] > 0.9).mean()), track_full=float(r["full"][:64].mean()),
                       random_body=float(r["last"][rand].mean()), own_body=float(r["last"][own].mean()),
                       p0_last=float(r["last"][p0].mean()), jumps=mind.log["jumps"])
            hist.append(row); json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
            log(f"[{stage}] data {len(X)} | tracking (64 space-A worlds): last fs {row['track_last']:.3f} "
                f"(>0.9: {row['track_solved']:.2f}; random body {row['random_body']:.3f}, own body {row['own_body']:.3f}), "
                f"full {row['track_full']:.3f} | P0 last {row['p0_last']:.3f} | jumps {row['jumps']}")
            if wb is not None:
                wb.log({k: v for k, v in row.items() if k != "stage"})

        # 1. explore: the random explorer MU starts as
        t0 = time.time()
        for _ in range(a.explore):
            n, s = train_names()
            explorer = (HandBabble(a.workers, rng, reflex=a.reflex, careful=a.careful) if a.babble == "hand"
                        else (lambda O: P.explore_action(O, rng)))
            if a.babble == "hand":
                explorer.pool = pool
            _, d = episode(pool, n, s, explorer, record=True, bench=a.task); X.add(d)
        log(f"explored {len(X)} transitions in {time.time() - t0:.0f}s")
        t0 = time.time(); M.train(m, X.Z, X.D(), dev, epochs=30, fresh=True, log=log, seed=a.seed); log(f"trained {time.time() - t0:.0f}s")
        track("explore")

        # 2. play: curiosity, no goal
        for r in range(a.play):
            mind = mind_for(a.workers, feel=True, emotion=False, N=200, iters=3, elite=20)
            n, s = train_names()
            _, d = episode(pool, n, s, lambda O: mind.act(O, play=True, noise=0.003, rng=rng), mind.observe, record=True, bench=a.task)
            X.add(d); M.train(m, X.Z, X.D(), dev, epochs=12, log=log, seed=a.seed + 1 + r, salience=a.salience, unroll=a.unroll)
            track(f"play {r + 1}")

        # 3. practice: goals pursued by imagination (in worlds the parent sets up, if the child has one)
        parent = make_parent(pool) if a.parent else None
        for r in range(a.practice):
            mind = mind_for(a.workers, feel=True, emotion=True, N=250, iters=3, elite=25)
            n, s = train_names()
            if parent is not None:
                n, s = parent_chooses(pool, parent, n, s)
            F, d = episode(pool, n, s, lambda O: mind.act(O, noise=0.003, rng=rng), mind.observe, record=True, bench=a.task)
            if parent is not None:
                parent.watch(F[:, -1], np.full(a.workers, mind.log["jumps"] / a.workers))
                log(f"   the parent sees the child at {parent.level:.3f} (frustration {parent.frustrated:.2f})")
            X.add(d); M.train(m, X.Z, X.D(), dev, epochs=12, log=log, seed=a.seed + 100 + r, salience=a.salience, unroll=a.unroll)
            track(f"practice {r + 1}")
        torch.save({"model": m.state_dict(), "dz": a.dz, "split": a.split}, os.path.join(a.out, "model.pt"))
        np.savez_compressed(os.path.join(a.out, "experience.npz"), **X.D())
        pool.close(); track_pool.close()

    if a.learn_only:                                                         # the test runs as separate jobs
        log("learned; model saved"); logf.close()
        return

    # 4. CausalWorld's protocols
    arms = [("MU", dict(feel=True, emotion=True), a.final)]
    if a.ablate:
        arms += [("MU without feel", dict(feel=False, emotion=True), a.ablate),
                 ("MU without emotion", dict(feel=True, emotion=False), a.ablate)]
        if MK.get("aim") == "imagined" or MK.get("approach_first"):
            arms += [("MU without imagined approach", dict(aim="ring", approach_first=False), a.ablate)]
    if a.arms:                                                               # run only these arms (parallel jobs)
        arms = [x for x in arms if x[0] in a.arms.split(",")]
    res = {}
    pj = os.path.join(a.out, "protocols.json")
    if a.resume and os.path.exists(pj):                                      # keep what a killed run already finished
        res = json.load(open(pj)); log("resuming:", {k: list(v) for k, v in res.items()})
    for arm, kw, n_ep in arms:
        todo = [pr for pr in PROTOCOLS if pr not in res.get(arm, {})]
        if not todo:
            continue
        tp = CWPool(n_ep, TASK, P.WORLD); res.setdefault(arm, {})
        for i, pr in enumerate(PROTOCOLS):
            if pr not in todo:
                continue
            t0 = time.time(); mind = mind_for(n_ep, **kw)
            F, _ = episode(tp, [pr] * n_ep, [10_000 * i + j for j in range(n_ep)], lambda O: mind.act(O), mind.observe, bench=a.task)
            r = metrics(F)
            res[arm][pr] = {k: [float(x) for x in v] for k, v in r.items()}
            res[arm][pr]["jumps"] = mind.log["jumps"]
            log(f"{arm:20s} {pr:4s}: last fs {r['last'].mean():.3f} ± {r['last'].std():.3f} | full {r['full'].mean():.3f} "
                f"| last-int {r['last_int'].mean():.3f} | >0.9 {np.mean(r['last'] > 0.9):.2f} | jumps {mind.log['jumps']} "
                f"| {time.time() - t0:.0f}s")
            if wb is not None:
                wb.log({f"{arm}/{pr}/last": float(r["last"].mean()), f"{arm}/{pr}/full": float(r["full"].mean())})
            json.dump(res, open(os.path.join(a.out, "protocols.json"), "w"))
        tp.close()
    log("summary (mean last fractional success): " + " | ".join(
        f"{arm}: " + " ".join(f"{pr} {np.mean(res[arm][pr]['last']):.2f}" for pr in PROTOCOLS) for arm in res))
    if wb is not None:
        wb.finish()
    log("done")


if __name__ == "__main__":
    main()
