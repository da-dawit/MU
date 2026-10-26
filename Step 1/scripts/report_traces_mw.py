"""What the traces of goals never met show (trace_mw_goals.py, OBS 5.213): for each goal, where MU aimed, how near the
thing it moved came to the hidden goal, and where the reward peaked.
  python scripts/report_traces_mw.py results/box_mw/box4/trace/L0 [more dirs]

Per goal: the goal's true place; per adaptation episode the best reward, the nearest each thing came to the goal, and
the tries (verb, on what, how far the aim was from the goal, where the thing ended). Then each goal is put in one class:
  aimed far      MU's aims never came within 5 cm of the goal (the search never went there)
  aimed, not got the aims came near, the thing never did (the doing failed: grasp, carry, the way)
  got near       the thing came within 5 cm, and success was not met (the last centimetres: depth, alignment)
  met            Meta-World's success was met in some adaptation episode
"""
import glob, json, os, sys
from collections import Counter, defaultdict

import numpy as np

NEAR = 0.05


def load(path):
    z = np.load(path, allow_pickle=False)
    S = z["steps"]; n = int(z["n_obj"]); tries = json.loads(str(z["tries"]))
    return dict(ep=S[:, 0].astype(int), hand=S[:, 1:4], things=S[:, 4:4 + 3 * n].reshape(len(S), n, 3),
                R=S[:, 4 + 3 * n], succ=S[:, 5 + 3 * n], target=z["target"], n=n, tries=tries,
                success=z["success"], belief=json.loads(str(z["belief"])))


def goal_report(name, d, verbose):
    t = d["target"]; out = []
    adapt = d["ep"] < 10
    dist = np.linalg.norm(d["things"] - t[None, None, :], axis=2)            # (steps, things)
    met = bool(d["succ"][adapt].max() > 0) if adapt.any() else False
    aims = [tr for tr in d["tries"] if tr["episode"] < 10 and tr.get("goal") is not None]
    aim_err = [float(np.linalg.norm(np.asarray(tr["goal"]) - t)) for tr in aims]
    got = float(dist[adapt].min()) if adapt.any() else np.inf
    k_best = int(np.argmin(dist[adapt].min(0))) if adapt.any() else -1
    if met:
        cls = "met"
    elif got < NEAR:
        cls = "got near"
    elif aim_err and min(aim_err) < NEAR:
        cls = "aimed, not got"
    else:
        cls = "aimed far"
    i_peak = int(np.argmax(np.where(adapt, d["R"], -np.inf)))
    peak_at = d["things"][i_peak, k_best] if k_best >= 0 else None
    out.append(f"{name}: {cls}; goal {np.round(t, 3)}; thing {k_best} came {got:.3f} m from it; nearest aim "
               f"{min(aim_err) if aim_err else float('nan'):.3f} m; reward peak {d['R'][i_peak]:.2f} with the thing "
               f"{np.linalg.norm(peak_at - t):.3f} m from the goal; belief {d['belief']}; evaluation {d['success'][10:].tolist()}")
    if verbose:
        for e in range(10):
            m = d["ep"] == e
            if not m.any():
                continue
            tr = [x for x in d["tries"] if x["episode"] == e]
            desc = "; ".join(f"{x['verb']}({x['who']}) aim {np.linalg.norm(np.asarray(x['goal']) - t):.2f} "
                             f"end {np.linalg.norm(np.asarray(x['x1']) - t):.2f} r {x['r']:.1f}" for x in tr[:6])
            out.append(f"   ep {e}: best reward {d['R'][m].max():.2f}; nearest {dist[m].min(0).round(3).tolist()}; {desc}")
    return cls, out


def main():
    dirs = [a for a in sys.argv[1:] if not a.startswith("-")]; verbose = "-v" in sys.argv
    by_task = defaultdict(Counter)
    for d_ in dirs:
        for p in sorted(glob.glob(os.path.join(d_, "*.npz"))):
            task = os.path.basename(p).split("_g")[0]
            cls, lines = goal_report(f"{os.path.basename(d_)}/{os.path.basename(p)[:-4]}", load(p), verbose)
            by_task[task][cls] += 1
            print("\n".join(lines))
    print("\nper task:")
    for task, c in sorted(by_task.items()):
        print(f"   {task:22s} " + ", ".join(f"{k} {v}" for k, v in c.most_common()))


if __name__ == "__main__":
    main()
