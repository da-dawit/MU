"""Shared loaders (read-only) for the ceiling analysis."""
import glob, json, os
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "box_f")
ARMS = {"JDV2": "cw5_jd_tests", "PV2": "cw5_practised_v2", "CNEW": "cw5_cf_new", "CNEW2": "cw5_cf2_new"}
TASKS = ("picking", "pushing", "pick_and_place", "stacking2")
FIELDS = ("last", "first_try", "lifted", "attempts", "max_rise", "held_steps", "near_goal")

def tests(arm, task):
    """dict of arrays over all worlds (lives x protocols x 20), plus 'prot' and 'life'."""
    fs = sorted(glob.glob(os.path.join(ROOT, ARMS[arm], "tests", f"think_{task}_{arm}_s*.json")))
    out = {k: [] for k in FIELDS + ("prot", "life")}
    for f in fs:
        life = int(f.split("_s")[-1].split(".")[0])
        for p, v in json.load(open(f)).items():
            if isinstance(v, dict) and "last" in v:
                n = len(v["last"])
                for k in FIELDS:
                    out[k] += list(v[k])
                out["prot"] += [p] * n; out["life"] += [life] * n
    return {k: np.asarray(v) for k, v in out.items()} if out["last"] else None

def probe_lives():
    P = os.path.join(ROOT, "cw5_grasp", "probe")
    return [os.path.join(P, "choice_scene_s0.json")] + [os.path.join(P, f"choice_dp_s{s}.json") for s in range(1, 5)]

def choice(task, files=None):
    """Y (worlds, 4 kinds, 4 copies), life index per world, plus per-candidate depth, rate, h."""
    Ys, L, D, R, H = [], [], [], [], []
    for li, f in enumerate(files or probe_lives()):
        d = json.load(open(f))
        for w in d["tasks"].get(task, {}).get("worlds", []):
            if len(w["real"]) == 16:
                Ys.append(np.reshape(w["real"], (4, 4))); L.append(li)
                D.append(np.reshape(w["depth"], (4, 4))); R.append(np.reshape(w["rate"], (4, 4))); H.append(np.reshape(w["h"], (4, 4)))
    return np.array(Ys, float), np.array(L), np.array(D), np.array(R), np.array(H)
