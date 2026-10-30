"""OBS 5.244's results (box D; run_box_d.sh): the body's grip reflexes, paired by world with the lives' own tests.

  python scripts/report_box_d.py [results/box_d] [--gate | --gate-e]     (--gate: exit 0 only if gate R holds;
      --gate-e: only if OBS 5.246's gate E holds; on the box, with results as the directory: run_box_d2/c4.sh)

1. **Gate R** (pre-registered): P_reflex - P on picking's development worlds, paired over (life, protocol, world), above
   zero (95% CI) and better in at least 4 of 5 lives. Pushing beside it (predicted within +-0.02).
2. **The combination:** P_reflex_nudge against P, against P_nudge (box next, OBS 5.238: what the reflexes add to the
   growing push) and against P_reflex (what the push adds to them).
3. **Learned grips:** PL_nudge - PL (OBS 5.233's learned-grip children, results/box_cw/cw5_gut2; predicted above on
   pushing), and PL_nudge - P_nudge (learned against designed grips, both pushing harder).
4. **The mechanism** (picking, lives 0 and 1, every step logged): with and without the reflexes (box C's step log, OBS
   5.243), the share of worlds reaching full success, of those still at full success at the episode's end, the mean
   steps at full success, the mean final success, and the reflexes' events (sink: a squeeze for a sinking block).
A missing arm or life is left out, never guessed.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_cw5_gut import load, compare, boot      # noqa: E402

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
D = ARGS[0] if ARGS else os.path.join(R, "box_d")
GATE = []; GATE_E = []
ARMS = {"P": (os.path.join(R, "box_cw/cw5_gut_r/tests"), "P"),
        "P_nudge": (os.path.join(R, "box_next/cw5_nudge/tests"), "PN"),
        "P_reflex": (os.path.join(D, "cw5_reflex/tests"), "PR"),
        "P_reflex_nudge": (os.path.join(D, "cw5_reflex_nudge/tests"), "PRN"),
        "PL": (os.path.join(R, "box_cw/cw5_gut2/tests"), "PL"),
        "PL_nudge": (os.path.join(D, "cw5_pl_nudge/tests"), "PLN"),
        "P_ease": (os.path.join(D, "cw5_ease/tests"), "PE"),
        "PL_ease": (os.path.join(D, "cw5_pl_ease/tests"), "PLE")}
DIAG = {"without (box C, OBS 5.243)": (os.path.join(R, "box_c/cw5_pickdiag/tests"), "PD"),
        "with the reflexes": (os.path.join(D, "cw5_reflex_diag/tests"), "PRD")}


def arms(task):
    rows = {}
    for name, (d, tag) in ARMS.items():
        r = load(d, task, tag)
        if not r:
            print(f"   {name:15s} (no tests in {os.path.relpath(d, R)})"); continue
        units = {(l, p): np.asarray(v["last"], float) for l, ps in r.items() for p, v in ps.items()}
        m, lo, hi = boot(units)
        per = {l: np.mean([np.mean(v["last"]) for v in ps.values()]) for l, ps in r.items()}
        print(f"   {name:15s} {m:.3f} [{lo:.3f}, {hi:.3f}] over {len(r)} lives | per life "
              + " ".join(f"s{l} {x:.3f}" for l, x in sorted(per.items())))
        rows[name] = r
    return rows


def gate(rows):
    A, B = rows.get("P"), rows.get("P_reflex")
    if not A or not B:
        print("   gate R: not yet (P_reflex's picking tests missing)"); GATE.append(False); return
    units = {}
    for l in sorted(set(A) & set(B)):
        for p in set(A[l]) & set(B[l]):
            x, y = np.asarray(A[l][p]["last"], float), np.asarray(B[l][p]["last"], float); n = min(len(x), len(y))
            units[l, p] = y[:n] - x[:n]
    m, lo, hi = boot(units)
    lives = sorted({l for l, _ in units})
    k = sum(np.mean(np.concatenate([v for (l2, _), v in units.items() if l2 == l])) > 0 for l in lives)
    ok = lo > 0 and k >= 4 and len(lives) == 5; GATE.append(ok)
    print(f"   GATE R {'HOLDS' if ok else 'FAILS'}: P_reflex - P on picking {m:+.3f} [{lo:+.3f}, {hi:+.3f}], better in {k} "
          f"of {len(lives)} lives (needs CI above zero and at least 4 of 5)")


def gate_e(rows_pick, rows_push):
    """OBS 5.246's gate E: P_ease above P_reflex_nudge on picking (paired CI above zero, better in at least 4 of 5 lives)
    and pushing not below -0.01."""
    def diff(rows):
        A, B = rows.get("P_reflex_nudge"), rows.get("P_ease")
        if not A or not B:
            return None
        units = {}
        for l in sorted(set(A) & set(B)):
            for p in set(A[l]) & set(B[l]):
                x, y = np.asarray(A[l][p]["last"], float), np.asarray(B[l][p]["last"], float); n = min(len(x), len(y))
                units[l, p] = y[:n] - x[:n]
        m, lo, hi = boot(units); lives = sorted({l for l, _ in units})
        k = sum(np.mean(np.concatenate([v for (l2, _), v in units.items() if l2 == l])) > 0 for l in lives)
        return m, lo, hi, k, len(lives)
    a, b = diff(rows_pick), diff(rows_push)
    if a is None or b is None:
        print("   gate E: not yet (P_ease's or P_reflex_nudge's tests missing)"); GATE_E.append(False); return
    ok = a[1] > 0 and a[3] >= 4 and a[4] == 5 and b[0] >= -0.01 and b[4] == 5
    GATE_E.append(ok)
    print(f"   GATE E {'HOLDS' if ok else 'FAILS'}: P_ease - P_reflex_nudge on picking {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}], "
          f"better in {a[3]} of {a[4]} lives; pushing {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}] (needs picking's CI above zero and "
          f"4 of 5, pushing at least -0.01)")


def mechanism():
    print("\n4. The mechanism (picking, lives 0-1, every step logged; per protocol pooled over the two lives)")
    for name, (d, tag) in DIAG.items():
        r = load(d, "picking", tag)
        if not r:
            print(f"   {name}: (no step logs in {os.path.relpath(d, R)})"); continue
        reach, kept, at_full, final, ev = [], [], [], [], {}
        for l, ps in r.items():
            for p, v in ps.items():
                st = np.asarray(v.get("steps", []), float)          # [step, world, (phase, fs, z, dist)]
                if st.ndim != 3:
                    continue
                fs = st[:, :, 1]
                full = fs >= 0.999
                reach += list(full.any(0)); kept += list(full[-1][full.any(0)])
                at_full += list(full.sum(0)); final += list(fs[-1])
                for e, c in (v.get("events") or {}).items():
                    ev[e] = ev.get(e, 0) + c
        if not reach:
            print(f"   {name}: (no steps recorded)"); continue
        print(f"   {name}: full success reached in {np.mean(reach):.0%} of {len(reach)} worlds; of those still at full "
              f"success at the end {np.mean(kept) if kept else 0:.0%}; steps at full success {np.mean(at_full):.0f}; "
              f"final success {np.mean(final):.3f}; events " + ", ".join(f"{e} {c}" for e, c in sorted(ev.items())))


def main():
    rows_of = {}
    for task in ("picking", "pushing"):
        print(f"\n{task}: development worlds, five lives (mean last fractional success, 95% CI over worlds)")
        rows = arms(task); rows_of[task] = rows
        if task == "picking":
            print("1."); gate(rows)
        print(" the comparisons (B - A, paired by world; lives resampled in the second interval):")
        for a, b, what in (("P", "P_reflex", "the reflexes (P_reflex - P)"),
                           ("P", "P_reflex_nudge", "the reflexes and the push (P_reflex_nudge - P)"),
                           ("P_nudge", "P_reflex_nudge", "what the reflexes add to the push (P_reflex_nudge - P_nudge)"),
                           ("P_reflex", "P_reflex_nudge", "what the push adds to the reflexes"),
                           ("PL", "PL_nudge", "the push on learned grips (PL_nudge - PL)"),
                           ("P_nudge", "PL_nudge", "learned against designed grips, both pushing (PL_nudge - P_nudge)"),
                           ("P_reflex_nudge", "P_ease", "loosen to move (P_ease - P_reflex_nudge, OBS 5.246)"),
                           ("PL_nudge", "PL_ease", "loosen to move, learned grips (PL_ease - PL_nudge, OBS 5.247)"),
                           ("P_ease", "PL_ease", "learned against designed grips, both easing (PL_ease - P_ease)")):
            compare(rows, a, b, what)
    print("\nOBS 5.246:"); gate_e(rows_of["picking"], rows_of["pushing"])
    mechanism()


if __name__ == "__main__":
    main()
    if "--gate" in sys.argv:
        sys.exit(0 if GATE and GATE[0] else 1)
    if "--gate-e" in sys.argv:
        sys.exit(0 if GATE_E and GATE_E[0] else 1)
