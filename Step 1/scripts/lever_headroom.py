"""Headroom pre-test for ANY candidate parent lever. Run this BEFORE building a controller.

Two questions must both be YES or no controller can win, and the experiment is void before it starts:

  Q1 RANGE   Does the knob move performance at all?
             spread across blind constants >> within-arm seed noise.
  Q2 MOVEMENT Does the BEST value of the knob change with the world's hidden state?
             If the argmax is the same in every condition, a single constant is optimal and a
             state-reading parent can only match it (and will pay a sampling-noise tax trying).

Evidence for why this exists (docs/OBS.md 5.7, 5.10, 5.11):
  entropy   spread 0.107 / noise 0.010 -> ratio 11  : had range, but its optimum tracks the CLOCK,
                                                      so a blind schedule beat every parent.
  eta_obj   spread 0.005 / noise 0.008 -> ratio 0.66: no range at all. 45 min of A100 wasted on a
                                                      controller for a knob that does nothing.

Usage (grid a knob across conditions, 3 seeds each):
  PYTHONPATH=. python scripts/lever_headroom.py --knob w_damage --values 0 0.25 0.5 1.0 \
      --conditions safe:1,0,0,0 fragile:1,1,0,1 --seeds 0 1 2 --out results/headroom_wd
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys
from pathlib import Path
import numpy as np


def parse_condition(c: str):
    """name:k_food,k_haz,k_nut,k_frag -> (name, [ints]) ; the world is pinned to that regime."""
    name, vals = c.split(":")
    return name, [int(x) for x in vals.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/step1.yaml")
    ap.add_argument("--knob", required=True, help="a key under parent: in the run config (e.g. w_damage, eta_obj)")
    ap.add_argument("--values", nargs="+", type=float, required=True)
    ap.add_argument("--conditions", nargs="+", default=["all:none"],
                    help="name:k_food,k_haz,k_nut,k_frag pinning the world, or all:none for the normal switching world")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--schedule", default=None, help="JSON for the curriculum schedule to hold fixed (defaults to the searched winner)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    SEARCHED = json.loads(args.schedule) if args.schedule else {
        "ent": [0.2158, 0.005], "lr": [1.4922, 0.6509], "gamma": [0.9561, 0.9657]}
    out = Path(args.out); (out / "logs").mkdir(parents=True, exist_ok=True); (out / "specs").mkdir(exist_ok=True)
    py = "/venv/main/bin/python" if os.path.exists("/venv/main/bin/python") else sys.executable

    cmds, cells = [], []
    for cname, cvals in (parse_condition(c) for c in args.conditions):
        for v in args.values:
            tag = f"{cname}_{args.knob}{v:g}".replace(".", "p")
            spec = {"method": "vanilla", "parent": {"schedule": SEARCHED, args.knob: v}}
            if cvals != [0] and cname != "all":
                spec["world"] = {"initial_regime": cvals, "regimes_enabled": False}
            (out / "specs" / f"{tag}.json").write_text(json.dumps(spec))
            for s in args.seeds:
                cmds.append(f"{py} scripts/run_sweep.py --config {args.config} --arm-json-file {out}/specs/{tag}.json "
                            f"--arm-name {tag} --seeds {s} --device {args.device} --threads 2 --out {out} "
                            f"--trace-rollouts 0 > {out}/logs/{tag}_s{s}.log 2>&1")
            cells.append((cname, v, tag))
    (out / "cmds.sh").write_text("\n".join(cmds) + "\n")
    print(f"{len(cmds)} runs = {len(args.conditions)} conditions x {len(args.values)} values x {len(args.seeds)} seeds", flush=True)
    subprocess.run(f"xargs -P {args.parallel} -I CMD bash -c CMD < {out}/cmds.sh", shell=True)

    # ---- read back and answer Q1 / Q2 ----
    table, noise = {}, []
    for cname, v, tag in cells:
        lv = []
        for f in (out / tag).glob("*_seed*.json"):
            if f.name.endswith(("_criteria.json", "_probes.json")):
                continue
            try: lv.append(float(json.load(open(f))["deployed"]["level"]))
            except Exception: pass
        if lv:
            table.setdefault(cname, {})[v] = (float(np.mean(lv)), float(np.std(lv)), len(lv))
            noise.append(float(np.std(lv)))
    sd = float(np.mean(noise)) if noise else float("nan")
    print(f"\n{'condition':12s} " + " ".join(f"{v:>12g}" for v in args.values) + "   argmax")
    argmaxes = {}
    for cname, row in table.items():
        best = max(row, key=lambda v: row[v][0]); argmaxes[cname] = best
        print(f"{cname:12s} " + " ".join(f"{row[v][0]:+12.4f}" if v in row else f"{'--':>12s}" for v in args.values) + f"   {best:g}")
    # Q1 must measure the KNOB's effect, i.e. the spread across knob values WITHIN a condition.
    # Measuring it across all cells instead mixes in the difference between the CONDITIONS, which is a
    # property of the worlds and not of the lever — that bug made w_damage pass with ratio 11.0 when
    # the knob's own effect was 0.0017 against 0.0019 of seed noise (ratio 0.87). See OBS 5.18.
    within = {c: (max(m for m, _, _ in row.values()) - min(m for m, _, _ in row.values()))
              for c, row in table.items() if len(row) > 1}
    spread = max(within.values()) if within else float("nan")
    across = ((max(m for row in table.values() for m, _, _ in row.values())
               - min(m for row in table.values() for m, _, _ in row.values())) if table else float("nan"))
    q1 = spread > 3 * sd
    q2 = len(set(argmaxes.values())) > 1
    print(f"\nQ1 RANGE:    knob effect WITHIN a condition {spread:.4f} vs seed noise {sd:.4f} "
          f"-> ratio {spread/max(sd,1e-9):.2f}   {'PASS' if q1 else 'FAIL (no controller can win)'}")
    print(f"             (per condition: { {c: round(v,4) for c,v in within.items()} };  "
          f"spread ACROSS conditions {across:.4f} — a property of the worlds, NOT of the knob)")
    if not q1:
        print("             Q2 is reported but meaningless when Q1 fails: the argmaxes are noise.")
    print(f"Q2 MOVEMENT: argmax per condition {argmaxes}   {'PASS' if q2 else 'FAIL (one constant is optimal; a clock or constant beats any parent)'}")
    print(f"\nVERDICT: {'build the controller' if (q1 and q2) else 'do NOT build a controller for this lever'}")
    json.dump(dict(table={k: {str(v): m for v, m in row.items()} for k, row in table.items()},
                   knob_effect_within=within, spread_across_conditions=across,
                   spread=spread, seed_noise=sd, q1_range=bool(q1), q2_movement=bool(q2),
                   argmax=argmaxes), open(out / "headroom.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
