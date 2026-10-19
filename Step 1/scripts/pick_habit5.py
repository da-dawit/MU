"""Which habit MU-3 lives with (ADR-E57): MU-3 v8, or v8 with the felt weight (hold), the twist's squeeze (tilt), or
both, from the A/B on the mass protocols (run_queue_cw5_mind3.sh stage H). Prints the flags for cw_think_life5 last.

  python scripts/pick_habit5.py results/cw_think5

The rule, fixed 2026-10-19 before any of these runs:
- Each arm is compared with v8 on the same worlds: the mean, over every (task, protocol) cell of the A/B, of its mean
  last fractional success minus v8's (cells weigh equally).
- An arm is eligible if it gains at least 0.02 and loses no more than 0.02 on any task's P0 (the default world).
- The eligible arm with the largest gain is chosen; with none eligible, v8.
"""
import json, os, sys
import numpy as np

ARMS = {"hold": "--hold_i 0.3 --tilt_grip 0", "tilt": "--hold_i 0 --tilt_grip 1", "both": "--hold_i 0.3 --tilt_grip 1"}
d = sys.argv[1] if len(sys.argv) > 1 else "results/cw_think5"


def load(task, arm):
    f = os.path.join(d, f"think_{task}_H{arm}.json")
    return json.load(open(f)) if os.path.exists(f) else {}


best, best_gain = "v8", 0.0
for arm in ARMS:
    diffs, harm, rows = [], 0.0, []
    for task in ("pushing", "picking", "pick_and_place", "stacking2"):
        base, alt = load(task, "8"), load(task, arm)
        for p in sorted(set(base) & set(alt)):
            b, x = np.asarray(base[p]["last"]), np.asarray(alt[p]["last"])
            if len(b) != len(x):
                continue
            diffs.append(float(x.mean() - b.mean())); rows.append(f"{task} {p} {b.mean():.3f}->{x.mean():.3f}")
            if p == "P0":
                harm = max(harm, float(b.mean() - x.mean()))
    gain = float(np.mean(diffs)) if diffs else float("nan")
    ok = bool(diffs) and gain >= 0.02 and harm <= 0.02
    print(f"{arm:5s}: gain {gain:+.3f} over {len(diffs)} cells, worst P0 loss {harm:.3f} -> "
          f"{'eligible' if ok else 'not eligible'} | " + "; ".join(rows), file=sys.stderr)
    if ok and gain > best_gain:
        best, best_gain = arm, gain
print(f"chosen: {best}", file=sys.stderr)
print(ARMS.get(best, "--hold_i 0 --tilt_grip 0"))
