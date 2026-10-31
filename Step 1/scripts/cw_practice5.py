"""Practice what fails (OBS 5.265, ADR-E81): after its life, MU practises in the training space only, and what it feels
there is written into its memory of grips. MU is Dawit Chun's idea.

  PYTHONPATH=. /venv/main/bin/python scripts/cw_practice5.py --life results/cw5_gut/lives/P_s0 \\
      --model <models>/objworld.pt --hand <models>/hand.pt --out results/cw5_practice/lives/P_s0 --seed 0 \\
      [--tasks picking,pushing] [--rounds 12] [--master 0.95] [--W 32] [--retries 3] [--H 150]

IDEA.md's way, as the life is lived:
- **Felt memory, written once** (ADR-E49): every try becomes one felt episode in MU's memory of grips: which faces, where,
  how hard it squeezed, how high the block rose and how long it stayed up, and **how far it carried the task** (the
  fractional success at the end). A grip is what it did, not only how it lifted (cw_think.Episode.valence).
- **Emotion steers what is practised:** a world where the try failed is tried again (the same block, the same goal), up
  to `--retries` times; at each retry frustration raises the temperature of thought (0.25 a retry, at most 1): further
  analogies come up and grips are varied more (the MU jump when stuck). A world done well is replaced by a fresh one.
- **Arousal sets how strongly it is written** (McGaugh 2004): a try that ended far from what imagination expected is
  written more strongly (strength 1 + the surprise, in tens of centimetres, at most 2).
- **Until mastered:** what MU has learned it should do every time. Each task is practised until MU succeeds (0.9 or
  more) on at least `--master` of the round's fresh worlds (not its retries) two rounds running, or for `--rounds`
  rounds at most; each round's success on fresh worlds is its mastery, reported.
- **No gradients, no reward function, no new weights:** the world and hand models, the stories and the gut are the
  life's own, frozen; only the memory of grips grows. Worlds: CausalWorld's P10 within space A, with and without the
  robot's default body, as the life's (seeds from 8,000,000 + 10,000 s: never a life's, play's or test's).
The body (ADR-E77, E80) comes from the environment, as in the tests. Writes <out>/felt_memory.pkl (the life's memory
with the practice added) and <out>/gut_mind.pkl (the life's, unchanged), and <out>/practice.json (each round).
"""
from __future__ import annotations

import argparse, json, os, pickle, shutil, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1.external import cw_think as TK                                       # noqa: E402
from step1.external.cw_objects import objects                                   # noqa: E402
import cw_objplan_test5 as T                                                    # noqa: E402
from cw_think_test5 import EPISODE, felt_memory, gut_mind                       # noqa: E402

DONE = 0.9            # a try that ended at this fractional success or more is done; below, the world is practised again
TEMP_STEP = 0.25      # frustration's temperature of thought, a retry


def practised_episode(plan, w, block_size, rise, held, carry, expected, real, source):
    """One felt episode from world w's try (cw_think.Episode): the grip it ended with, what it did, and how strongly it is
    written (1 + the surprise between what imagination expected and what happened, in tens of cm, at most 2)."""
    num = lambda x: x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    use = num(plan.use[w]).astype(bool)
    surprise = abs(float(real) - float(expected)) / 0.10 if np.isfinite(expected) else 0.0
    return TK.Episode(face=num(plan.face[w]).astype(int).copy(), lat=num(plan.lat[w]).astype(float).copy(),
                      hfrac=num(plan.hfrac[w]).astype(float).copy(), touching=use.copy(), depth=float(num(plan.depth[w])),
                      rate=float(num(plan.rate[w])), size=np.asarray(block_size, float).copy(), rise=float(rise),
                      held=int(held), strength=float(min(1.0 + surprise, 2.0)), source=source, carry=float(carry))


def next_worlds(seeds, names, finals, tries, fresh, retries):
    """The next round's worlds: a world whose try fell short (below DONE) is tried again, up to `retries` times; others
    get a fresh seed (from the iterator `fresh`). Returns (seeds, names, tries, temperatures)."""
    s2, n2, t2 = [], [], []
    for s, n, f, k in zip(seeds, names, finals, tries):
        if f < DONE and k < retries:
            s2.append(s); n2.append(n); t2.append(k + 1)
        else:
            s2.append(next(fresh)); n2.append(n); t2.append(0)
    return s2, n2, t2, [min(1.0, TEMP_STEP * k) for k in t2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--life", required=True); ap.add_argument("--model", required=True); ap.add_argument("--hand", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", default="picking,pushing"); ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--master", type=float, default=0.95, help="mastery: this share of fresh worlds done, two rounds running")
    ap.add_argument("--W", type=int, default=32); ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--H", type=int, default=150)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("MU3_THREADS", "2")))
    from step1.external.cw_client import CWPool
    import cw_pilot as P
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    mem = felt_memory(os.path.join(a.life, "felt_memory.pkl"), log); n0 = len(mem)
    wm, hand = T.load_model(a.model, dev), T.load_hand(a.hand, dev)
    shutil.copy(os.path.join(a.life, "gut_mind.pkl"), os.path.join(a.out, "gut_mind.pkl"))   # the life's, unchanged
    hist = []; rng_seed = 8_000_000 + 10_000 * a.seed
    for task in a.tasks.split(","):
        fresh = iter(range(rng_seed + 1_000 * (["pushing", "picking"].index(task) if task in ("pushing", "picking") else 2),
                           10 ** 9))
        pool = CWPool(a.W, {"task_generator_id": task}, P.WORLD); lay = pool.describe()
        mind, _ = gut_mind(a.life, wm, hand, mem, a.W, device=dev, task=task, H=a.H)   # stories and gut frozen;
        seeds = [next(fresh) for _ in range(a.W)]; names = ["P10" if i % 2 else "P10d" for i in range(a.W)]   # memory live
        tries = [0] * a.W; temps = [0.0] * a.W; ep_len = EPISODE.get(task, 250); mastered = 0
        for r in range(a.rounds):
            t0 = time.time()
            O = T.start(pool, lay, task, names, seeds); ob = objects(O, lay)
            mind.reset(ob); mind.temperature = np.asarray(temps, float).copy()   # frustration carried from the last try
            fs = np.zeros(a.W)
            for t in range(ep_len):
                O, _, _, I = pool.step(mind.act(ob)); ob = objects(O, lay)
                fs = np.array([i_.get("fractional_success", 0.0) for i_ in I], float)
            written = 0
            for w in range(a.W):                                          # every try, written once
                if mind.plan is None or not bool(np.asarray(mind.plan.use[w].cpu()).any()) or not mind.lifted_once[w]:
                    continue
                b = int(mind.plan.block[w]); size = ob["movable"][w, b, 0:3]
                real = float(np.linalg.norm(ob["movable"][w, b, 3:6] - ob["goal"][w, 0, 3:6])) if len(ob["goal"][w]) else 0.0
                mem.write(practised_episode(mind.plan, w, size, mind.max_rise[w], mind.held_steps[w], fs[w],
                                            float(getattr(mind, "expect", np.full(a.W, np.nan))[w]), real,
                                            f"practice {task} {names[w]} seed {seeds[w]} try {tries[w]}"))
                written += 1
            new_ = np.array([k == 0 for k in tries])                       # mastery: the round's fresh worlds
            mastery = float((fs[new_] >= DONE).mean()) if new_.any() else float("nan")
            row = dict(task=task, round=r + 1, F_last=float(fs.mean()), done=int((fs >= DONE).sum()),
                       retried=int(sum(k > 0 for k in tries)), fresh=int(new_.sum()), mastery=mastery,
                       written=written, memory=len(mem), seconds=round(time.time() - t0))
            hist.append(row); log(f"[practice {r + 1}] {task}: last fs {row['F_last']:.3f}, {row['done']} of {a.W} done; "
                                  f"mastery {mastery:.2f} on {row['fresh']} fresh worlds; {row['retried']} retried, "
                                  f"{written} written, memory {len(mem)} ({row['seconds']}s)")
            mastered = mastered + 1 if np.isfinite(mastery) and mastery >= a.master else 0
            pickle.dump(mem, open(os.path.join(a.out, "felt_memory.pkl"), "wb"))
            json.dump(dict(rounds=hist, before=n0, args=vars(a)), open(os.path.join(a.out, "practice.json"), "w"), indent=1)
            if mastered >= 2:                                             # mastered: two rounds running
                log(f"[practice] {task} mastered after {r + 1} rounds"); break
            seeds, names, tries, temps = next_worlds(seeds, names, fs, tries, fresh, a.retries)
        pool.close()
    log(f"practised: {len(mem) - n0} felt tries added to {n0} lifts; {os.path.join(a.out, 'felt_memory.pkl')}")


if __name__ == "__main__":
    main()
