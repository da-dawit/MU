"""Emotion's act values learn their context again from a grown MU's own life (OBS 5.142).

  PYTHONPATH=. /venv/main/bin/python scripts/refit_heads5.py --life results/cw_life5_g0 --out results/cw_life5_g0s

The feeling (GRU, z) stays as it grew. The forecast heads also read whether someone is there to answer a call, start
exactly where the old ones were (that input weighs 0) and train on the life record (lives.npz), an act's effect learned
from the self-experiments as in life. By default only the call's heads learn (--factors social): refitting every head
rewrote how much it thinks and holds too (OBS 5.142), which the flaw never touched. Writes <out>/mind4.pt (affect_nc 1) with the rest of the life
(world model, memory, the parent's record, lives, history), and the fixed arms' finished tests, which never read the
heads and see the same feeling. Prints, before and after, what emotion itself chooses at its decisions by energy and
presence (call, deep thinking, hold), and writes the same to <out>/refit.json.
"""
from __future__ import annotations

import argparse, json, os, shutil, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from step1.external import cw_mu4 as M4                                        # noqa: E402

FIXED_TESTS = ("test5_pushing_fixed.json", "test5_pushing_fixeddeep.json", "test5_picking_fixed.json")
LIFE_FILES = ("model.pt", "memory_caregiver.pkl", "lives.npz", "history.json", "log.txt")


def load_lives(path):
    z = np.load(path, allow_pickle=True); dead = z["dead"]
    return [dict(x=z[f"x_{i}"], a=z[f"a_{i}"], D=z[f"D_{i}"], wi=z[f"wi_{i}"], dec=z[f"dec_{i}"], ev=z[f"ev_{i}"],
                 xm=z[f"xm_{i}"], dead=bool(dead[i])) for i in range(len(dead))]


@torch.no_grad()
def own_choices(aff, segs, dev, last=250):
    """Emotion's own choice (the mean of its beliefs, as at test) at each life's decisions in its last `last` records:
    acts (n, 6), energy (n,), someone there (n,)."""
    T, E = max(len(s["x"]) for s in segs), len(segs)
    X = np.zeros((T, E, M4.NX), np.float32)
    for j, s in enumerate(segs):
        X[:len(s["x"]), j] = s["x"]
    Xt = torch.as_tensor(X, device=dev); h, zs = aff.init_state(E, dev); Z = torch.zeros(T, E, 8, device=dev)
    for t in range(T):
        h, zs, Z[t] = aff.cell(Xt[t], h, zs)
    zd, xd = [], []
    for j, s in enumerate(segs):
        n = len(s["x"]); t0 = max(0, n - last)
        m = np.nonzero(s["dec"][t0:n] > 0)[0] + t0
        zd.append(Z[torch.as_tensor(m, device=dev), j]); xd.append(s["x"][m])
    zd, xd = torch.cat(zd), np.concatenate(xd)
    c = torch.as_tensor(xd[:, M4.X_PRESENT:M4.X_PRESENT + 1], device=dev) if aff.nc else None
    acts = M4.choose_acts(aff, zd, age=np.full(len(zd), 1e6), rng=np.random.default_rng(0), beta0=0.0, eps0=0.0,
                          eps1=0.0, c=c, e=xd[:, 0])
    return acts, xd[:, 0], xd[:, M4.X_PRESENT] > 0.5


def table(acts, e, there, label, log):
    out = {}
    log(f"{label}: emotion's own choices at its decisions in the last 250 steps of each life (n {len(e)})")
    for nm, msk in (("someone there", there), ("alone", ~there)):
        for lo, hi in ((0.0, 0.3), (0.3, 0.6), (0.6, 1.01)):
            mm = msk & (e >= lo) & (e < hi)
            if mm.sum() < 20:
                continue
            r = dict(n=int(mm.sum()), call=float(np.mean(acts[mm, 4] == 1)), deep=float(np.mean(acts[mm, 0] == 2)),
                     hold=float(np.mean(acts[mm, 3] == 1)))
            out[f"{nm}, energy {lo:.1f}-{hi:.1f}"] = r
            log(f"  {nm:13s} energy {lo:.1f}-{hi:.1f} (n {r['n']:5d}): call {r['call']:.2f} | deep thinking "
                f"{r['deep']:.2f} | hold {r['hold']:.2f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--life", default="results/cw_life5_g0")
    ap.add_argument("--out", default="results/cw_life5_g0s")
    ap.add_argument("--steps", type=int, default=3000, help="as the life's last (consolidating) fit")
    ap.add_argument("--seed", type=int, default=5142)
    ap.add_argument("--boot", type=int, default=0, help="1: each head learns from its own resample of the lives")
    ap.add_argument("--eff_kc", type=float, default=0.0, help="> 0: a call's certain cost (the body's k_c) counted "
                    "exactly; the heads learn only what a call brings, judged at 10 steps (OBS 5.145)")
    ap.add_argument("--factors", default="social", help="the acts whose heads learn: 'social' (the call: the only act "
                    "whose worth hangs on someone being there; every other head stays as it grew) or 'all'")
    a = ap.parse_args()
    names = [n for n, _ in M4.FACTORS]
    factors = None if a.factors == "all" else [names.index(f) for f in a.factors.split(",")]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    ck = torch.load(os.path.join(a.life, "mind4.pt"), map_location=dev)
    old = M4.load_affect(ck, dev)
    if old.nc:
        log(f"{a.life}: its act values already read their context (affect_nc {old.nc}); nothing to refit"); return
    segs = load_lives(os.path.join(a.life, "lives.npz"))
    new = M4.with_context(old, 1)
    with torch.no_grad():                                        # the copy starts exactly where the old heads were
        z = torch.randn(64, 8, device=dev); acts = torch.as_tensor(np.random.default_rng(0).integers(0, 2, (64, 6)),
                                                                   device=dev)
        for c in (torch.zeros(64, 1, device=dev), torch.ones(64, 1, device=dev)):
            gap = (new.predict(z, acts, c=c) - old.predict(z, acts)).abs().max().item()
            assert gap < 1e-5, f"the copy is not the old affect ({gap})"
    new.eff_kc = a.eff_kc                       # then the call's exact, gated cost (OBS 5.145), which changes the call
    before = table(*own_choices(old, segs, dev), "before", log)
    t0 = time.time()
    loss = M4.train_affect(new, segs, dev, steps=a.steps, seed=a.seed, log=log, heads_only=True, factors=factors, boot=bool(a.boot))
    log(f"heads refit in {time.time() - t0:.0f}s")
    after = table(*own_choices(new, segs, dev), "after", log)
    os.makedirs(a.out, exist_ok=True)
    ck2 = dict(ck); ck2["affect"] = new.state_dict(); ck2["affect_nc"] = new.nc; ck2["affect_eff_kc"] = new.eff_kc
    ck2["refit"] = dict(life=a.life, steps=a.steps, seed=a.seed, loss=loss, factors=a.factors, boot=a.boot,
                        eff_kc=a.eff_kc, obs="5.142")
    torch.save(ck2, os.path.join(a.out, "mind4.pt"))
    for f in LIFE_FILES + FIXED_TESTS:
        if os.path.exists(os.path.join(a.life, f)):
            shutil.copy2(os.path.join(a.life, f), os.path.join(a.out, f))
    json.dump(dict(before=before, after=after, loss=loss, steps=a.steps), open(os.path.join(a.out, "refit.json"), "w"),
              indent=1)
    log(f"saved {a.out}/mind4.pt (affect_nc 1); copied {', '.join(f for f in LIFE_FILES + FIXED_TESTS if os.path.exists(os.path.join(a.out, f)))}")


if __name__ == "__main__":
    main()
