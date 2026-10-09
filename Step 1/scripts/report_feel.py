"""USING WHAT MU FEELS (OBS 5.78): mu2e11 = mu2e9 + (1) every felt reading compared with what each past case felt (its
probe touch, else the reading taken while acting on it), (2) "at least this tight" readings treated as bounds (heft_bound),
(3) "felt alike" = MU's own law says the needs differ by less than half a level step (width 0.17 / b), (4) when the feel
contradicts the looks, MU doubts the looks and recalls what felt alike, across kinds.

  python "Step 1/scripts/report_feel.py" ["Step 1/results/mind2_remote/mind2"]

Stable runs (seeds 150-159; each run's test streams include the two-kind changed world and, on press, a COLD ROOM where six of
the seven button kinds stiffen x1.4 at once) and the changing world (seeds 200-209; exploratory, no prediction).

Predictions, fixed 2026-10-09 BEFORE any batch result. Development (seed 1; 300-object life, then 40 changed / 60 cold-room
objects; changed first-try mu2e9 -> mu2e11): grasp 0.78 -> 0.78, press 0.21 -> 0.50, twist 0.56 -> 0.56, drawer 0.88 -> 0.88,
push 0.88 -> 0.94; cold room 0.77 -> 0.79; stable life within +-0.002 except twist +0.005. On press the gain is the
feel-matching alone (doubt on or off: identical); on push it is the doubt (off: 0.88).
  F1  first-try on the changed objects of the changed world, mu2e11 - mu2e9: mean > 0 on at least 3 of the 5 tasks, and
      paired 95% CI lower bound > 0 on press.
  F2  no cost in a stable world: online AUC over 3,000 objects, mu2e11 - mu2e9: CI lower bound > -0.005 on EVERY task.
  F3  the cold room (press): first-try on its changed objects, mu2e11 - mu2e9: mean > 0.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_suite import ci, load, metrics                    # noqa: E402

TASKS = ("grasp", "push", "twist", "press", "drawer")
A, B = "mu2e11", "mu2e9"


def ft(rows):
    ch = [r for r in rows if r["family"].endswith(("_wet", "_sticky", "_cold", "_swollen", "_polished"))]
    return float(np.mean([r["first_try"] == "held" for r in ch])) if ch else np.nan


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "Step 1/results/mind2_remote/mind2"
    V = lambda ok: "PASS" if ok else "FAIL"
    pos = 0; n = 0; press_ok = False; oks = []
    for t in TASKS:
        st = load(f"{root}/stable", t)
        if A not in st or B not in st:
            continue
        seeds = sorted(set(st[A]) & set(st[B]))
        d = [ft(st[A][s]["changed_rows"]) - ft(st[B][s]["changed_rows"]) for s in seeds]
        m, lo, hi = ci([v for v in d if np.isfinite(v)]); n += 1; pos += m > 0
        if t == "press":
            press_ok = lo > 0
        da = [metrics(st[A][s])["auc3000"] - metrics(st[B][s])["auc3000"] for s in seeds]
        ma, la, ha = ci(da); oks.append(la > -0.005)
        print(f"{t:7s} changed first-try {A} - {B} {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | stable AUC {ma:+.4f} [{la:+.4f}, {ha:+.4f}] (n={len(seeds)})")
        if t == "press" and all("changed_all_rows" in st[x][s] for x in (A, B) for s in seeds):
            dc = [ft(st[A][s]["changed_all_rows"]) - ft(st[B][s]["changed_all_rows"]) for s in seeds]
            mc, lc, hc = ci([v for v in dc if np.isfinite(v)])
            print(f"F3 press cold room first-try {A} - {B} {mc:+.3f} [{lc:+.3f}, {hc:+.3f}] -> {V(mc > 0)}")
        ns = load(f"{root}/nonstat", t)
        if A in ns and B in ns:
            sn = sorted(set(ns[A]) & set(ns[B]))
            dn = [float(np.mean(ns[A][s]["online"]["score"])) - float(np.mean(ns[B][s]["online"]["score"])) for s in sn]
            mn, ln, hn = ci(dn)
            print(f"        (exploratory) changing-world AUC {A} - {B} {mn:+.4f} [{ln:+.4f}, {hn:+.4f}]")
    print(f"F1 -> {V(n > 0 and pos >= 3 and press_ok)} ({pos}/{n} tasks with mean > 0; press CI LB > 0: {press_ok})")
    print(f"F2 -> {V(bool(oks) and all(oks))}")


if __name__ == "__main__":
    main()
