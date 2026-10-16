"""The planner screens (OBS 5.152) as one table: every configuration x every task (P0, or D0; 20 worlds each).

  python scripts/report_screen5.py [results/box_cw/cw_objects5]
"""
import glob, json, os, re, sys
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "results/box_cw/cw_objects5"
TASKS = ["pushing", "picking", "stacking2", "pick_and_place", "general", "towers", "creative_stacked_blocks"]
SHORT = {"pushing": "push", "picking": "pick", "stacking2": "stack2", "pick_and_place": "pnp", "general": "general",
         "towers": "towers", "creative_stacked_blocks": "creative"}
rows = {}
for f in glob.glob(os.path.join(d, "objplan_*_scr*.json")):
    m = re.match(r"objplan_(.+)_scr(.+)\.json", os.path.basename(f))
    task, cfg = m.group(1), m.group(2)
    r = json.load(open(f)); w = "P0" if "P0" in r else "D0" if "D0" in r else None
    if w:
        rows.setdefault(cfg, {})[task] = float(np.mean(r[w]["last"]))
for task in TASKS:                                   # the still hand (D0 of the harder tasks)
    f = os.path.join(d, f"null_{task}.json")
    if os.path.exists(f) and "D0" in json.load(open(f)):
        rows.setdefault("still hand", {})[task] = float(np.mean(json.load(open(f))["D0"]["last"]))
print(f"{'config':12s} " + " ".join(f"{SHORT[t]:>8s}" for t in TASKS))
for cfg in sorted(rows, key=lambda c: (c == "still hand", c)):
    print(f"{cfg:12s} " + " ".join(f"{rows[cfg][t]:8.3f}" if t in rows[cfg] else f"{'-':>8s}" for t in TASKS))
