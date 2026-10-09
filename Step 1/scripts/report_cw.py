"""Verdicts for MU on CausalWorld pushing: C1-C6 (OBS 5.85), U1-U3 (OBS 5.87), M1-M3 (OBS 5.88).

  python scripts/report_cw.py [--mu2 results/cw_mu2] [--mu3 results/cw_mu3]

Paired bootstrap 95% CIs (episodes j of protocol i share the same world in every arm: seed 10_000*i + j).
"""
from __future__ import annotations

import argparse, glob, json, os
import numpy as np

PROTOCOLS = [f"P{i}" for i in range(12)]
PHYSICS = ["P1", "P2", "P7", "P8", "P9", "P10", "P11"]


def boot_ci(d, n=4000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(res, a, b, protos, metric="last"):
    diffs = []
    for p in protos:
        x, y = np.asarray(res[a][p][metric]), np.asarray(res[b][p][metric]); n = min(len(x), len(y))
        diffs.append(x[:n] - y[:n])
    return boot_ci(np.concatenate(diffs))


def mean_last(res, arm, p, n=None):
    x = np.asarray(res[arm][p]["last"]); return float(x[:n].mean() if n else x.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mu2", default="results/cw_mu2")
    ap.add_argument("--mu3", default="results/cw_mu3")
    ap.add_argument("--arms_glob", default="cw_v22_*", help="sibling directories holding one arm each")
    a = ap.parse_args()
    out = []
    say = lambda s: (print(s), out.append(s))
    hist = json.load(open(os.path.join(a.mu2, "history.json")))
    res = {}
    for d in [a.mu2] + sorted(glob.glob(os.path.join(os.path.dirname(a.mu2.rstrip("/")) or ".", a.arms_glob))):
        f = os.path.join(d, "protocols.json")
        if os.path.exists(f):                                        # arms tested as parallel jobs, one per directory
            res.update(json.load(open(f)))
    say("== MU on CausalWorld pushing: mean last fractional success per protocol (CausalWorld's own protocols) ==")
    say("arm".ljust(22) + " ".join(p.rjust(5) for p in PROTOCOLS) + "   mean")
    for arm in res:
        row = [mean_last(res, arm, p) for p in PROTOCOLS if p in res[arm]]
        say(arm.ljust(22) + " ".join(f"{v:5.2f}" for v in row) + f"  {np.mean(row):5.3f}")
    say("")
    first, last = hist[0], hist[-1]
    c1 = last["track_last"] > first["track_last"] and last["track_last"] >= 0.70
    say(f"C1 learning: tracking {first['track_last']:.3f} ({first['stage']}) -> {last['track_last']:.3f} ({last['stage']}); "
        f"P0 {first['p0_last']:.3f} -> {last['p0_last']:.3f}  => {'PASS' if c1 else 'FAIL'}")
    c2v = {p: mean_last(res, "MU", p) for p in ["P0", "P1", "P3", "P4", "P5", "P7", "P10"]}
    say(f"C2 space A >= 0.65 each: " + ", ".join(f"{p} {v:.2f}" for p, v in c2v.items())
        + f"  => {'PASS' if min(c2v.values()) >= 0.65 else 'FAIL'}")
    B = np.mean([mean_last(res, "MU", p) for p in ["P6", "P8", "P9", "P11"]])
    A = np.mean([mean_last(res, "MU", p) for p in ["P4", "P5", "P7", "P10"]])
    say(f"C3 space B / space A = {B:.3f} / {A:.3f} = {B / A:.2f} (>= 0.80)  => {'PASS' if B >= 0.8 * A else 'FAIL'}")
    if "MU without feel" in res:
        m, lo, hi = paired(res, "MU", "MU without feel", PHYSICS)
        say(f"C4 feel (physics protocols): MU - no feel = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  => {'PASS' if lo > 0 else 'FAIL'}")
        m, lo, hi = paired(res, "MU", "MU without feel", PROTOCOLS)
        say(f"   (all protocols: {m:+.3f} [{lo:+.3f}, {hi:+.3f}])")
    if "MU without emotion" in res:
        m, lo, hi = paired(res, "MU", "MU without emotion", PROTOCOLS)
        say(f"C5 emotion (all protocols): MU - no emotion = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  => {'PASS' if lo > 0 else 'FAIL'}")
        for p in PROTOCOLS:
            mm, l2, h2 = paired(res, "MU", "MU without emotion", [p])
            out.append(f"     {p}: {mm:+.3f} [{l2:+.3f}, {h2:+.3f}]")
    say("C6 published baselines: see OBS (the paper's per-protocol numbers)")
    pj = os.path.join(a.mu2, "probe.json")
    if os.path.exists(pj):
        pr = json.load(open(pj)); A_, B_ = pr["A"], pr["B"]
        bm = [k for k in A_ if k.startswith("R2 z body -> finger")]; wm = [k for k in A_ if k.startswith("R2 z world -> finger")]
        if bm and wm:
            u1a = A_[bm[0]] >= 0.5 and A_[bm[0]] > A_[wm[0]]
            wb = max(A_.get("R2 z world -> cube mass", -9), A_.get("R2 z world -> floor friction", -9))
            bb = {k: A_.get(f"R2 z body -> {k}", -9) for k in ("cube mass", "floor friction")}
            u1b = (A_.get("R2 z world -> cube mass", -9) > bb["cube mass"]) or (A_.get("R2 z world -> floor friction", -9) > bb["floor friction"])
            say(f"U1 knowing itself: finger mass R2 body {A_[bm[0]]:.2f} vs world {A_[wm[0]]:.2f}; world physics R2 world "
                f"{wb:.2f} (cube mass body {bb['cube mass']:.2f}, floor body {bb['floor friction']:.2f})  => {'PASS' if u1a and u1b else 'FAIL'}")
        ea, eb = A_["open loop"]["k=12"]["pos mm"], B_["open loop"]["k=12"]["pos mm"]
        say(f"U2 open-loop 12-step cube error: A {ea:.1f} mm, B {eb:.1f} mm, ratio {eb / ea:.2f} (<= 1.5)  => {'PASS' if eb <= 1.5 * ea else 'FAIL'}")
        rho = A_["self: rho(imagined err, final err)"]
        say(f"U3 predicting itself: Spearman rho {rho:.2f} (>= 0.5)  => {'PASS' if rho >= 0.5 else 'FAIL'}")
        say("   probe detail: " + json.dumps({"A": {k: v for k, v in A_.items() if k != "open loop"}, "B": {k: v for k, v in B_.items() if k != "open loop"}}))
    p3 = os.path.join(a.mu3, "protocols.json")
    if os.path.exists(p3):
        r3 = json.load(open(p3)); n = min(len(r3[k]["P0"]["last"]) for k in r3)
        comp = {k: np.mean([r3[k][p]["evals_per_decision"] for p in PROTOCOLS]) for k in r3}
        fsm = {k: np.mean([mean_last(r3, k, p) for p in PROTOCOLS]) for k in r3}
        say("v3 arms: " + ", ".join(f"{k} fs {fsm[k]:.3f}, {comp[k] / 1e3:.0f}k imagined states/decision" for k in r3))
        if "budget" in r3 and "full" in r3:
            say(f"M1 efficient: compute ratio {comp['budget'] / comp['full']:.2f} (<= 0.33), fs {fsm['budget']:.3f} vs {fsm['full']:.3f} "
                f"(within 0.02)  => {'PASS' if comp['budget'] <= comp['full'] / 3 and fsm['budget'] >= fsm['full'] - 0.02 else 'FAIL'}")
            mu21 = np.mean([mean_last(res, "MU", p, n) for p in PROTOCOLS])
            m, lo, hi = boot_ci(np.concatenate([np.asarray(r3["full"][p]["last"][:n]) - np.asarray(res["MU"][p]["last"][:n]) for p in PROTOCOLS]))
            say(f"M2 memory helps imagination: full+memory {fsm['full']:.3f} vs v2.1 {mu21:.3f}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  => {'PASS' if m >= 0 else 'FAIL'}")
        if "budget" in r3 and "familiar" in r3:
            m, lo, hi = paired(r3, "budget", "familiar", PHYSICS)
            say(f"M3 emotion budget vs familiarity budget (physics protocols): {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  => {'PASS' if m >= 0 else 'FAIL'}")
    open(os.path.join(a.mu2, "verdict.txt"), "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
