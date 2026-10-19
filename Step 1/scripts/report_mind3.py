"""Does emotion buy MU-3 performance? (ADR-E57; math/18 E1.) Paired by world: the same 20 worlds per protocol in
every arm.

  python scripts/report_mind3.py [results/cw_think5]

Per task:
- each arm's mean last fractional success over its protocols;
- emotion minus the habit (fixed), and the feeling held at its mean (z_mean) minus the habit, with paired bootstrap
  95% intervals over all (protocol, world) pairs;
- on how many protocols emotion is better and worse;
- how often each mental act left the habit, and the body at the end (energy, the most worn finger).
Arms: think_<task>_M<arm>.json (run_queue_cw5_mind3.sh stage T).
"""
import json, os, sys
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "results/cw_think5"
FACT = ("think", "risk", "plast", "commit", "social", "jump")
rng = np.random.default_rng(0)


def load(task, arm):
    f = os.path.join(d, f"think_{task}_M{arm}.json")
    return json.load(open(f)) if os.path.exists(f) else {}


def paired(a, b):
    """Mean of a - b over pairs, and a bootstrap 95% interval."""
    x = np.asarray(a) - np.asarray(b)
    boot = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)]
    return x.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


for task in ("pushing", "picking", "pick_and_place", "stacking2"):
    arms = {arm: load(task, arm) for arm in ("fixed", "emotion", "z_mean")}
    if not arms["fixed"]:
        continue
    ps = [p for p in arms["fixed"] if all(p in r for r in arms.values() if r)]
    print(f"== {task}: {len(ps)} protocols")
    for arm, r in arms.items():
        if r:
            print(f"   {arm:8s} {np.mean([np.mean(r[p]['last']) for p in ps]):.3f}")
    for arm in ("emotion", "z_mean"):
        r = arms[arm]
        if not r:
            continue
        a_ = np.concatenate([r[p]["last"] for p in ps]); b_ = np.concatenate([arms["fixed"][p]["last"] for p in ps])
        m, lo, hi = paired(a_, b_)
        better = sum(np.mean(r[p]["last"]) > np.mean(arms["fixed"][p]["last"]) + 1e-9 for p in ps)
        worse = sum(np.mean(r[p]["last"]) < np.mean(arms["fixed"][p]["last"]) - 1e-9 for p in ps)
        dep = np.mean([r[p].get("departed", [0] * 6) for p in ps], 0)
        print(f"   {arm} - fixed: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] over {len(a_)} worlds; better on {better}, worse on "
              f"{worse} of {len(ps)} protocols | left the habit: " + " ".join(f"{f} {v:.2f}" for f, v in zip(FACT, dep))
              + f" | energy at the end {np.mean([np.mean(r[p].get('energy', [np.nan])) for p in ps]):.2f}, worst wear "
              f"{np.mean([np.mean(r[p].get('wear', [np.nan])) for p in ps]):.2f}")
        print("     per protocol (arm / fixed): " + "  ".join(
            f"{p} {np.mean(r[p]['last']):.2f}/{np.mean(arms['fixed'][p]['last']):.2f}" for p in ps))
