"""One W&B run per stage that streams its results off the box while they are made (OBS 5.120: a box that stops
answering must not take the results with it). Every minute it uploads the files that changed (json, txt, log, and
the saved mind: model.pt, mind4.pt, memory_caregiver.pkl, lives.npz)
under the watched directories and logs each new life round and tracking from their history.json; when the stage's
marker appears it uploads everything once more as an artifact (as upload_results.py) and ends.
One run per stage, never per process (Dawit, 2026-10-09: the per-job runs flooded his inbox).

  python scripts/wb_stream.py --name S2 --until results/cw_stage_S2.done results/cw_life5_g0 [more dirs ...]
"""
from __future__ import annotations

import argparse, json, os, time
from pathlib import Path

SMALL = (".json", ".txt", ".log", ".pt", ".pkl", ".npz",     # the saved mind too: S3 can start on another box
         ".gif", ".png")                                       # and the rollout videos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--until", required=True, help="the stage marker that ends the stream")
    ap.add_argument("--every", type=float, default=60.0)
    a = ap.parse_args()
    import wandb, yaml
    cfg = yaml.safe_load(open("configs/step1.yaml")).get("wandb", {})
    run = wandb.init(project=cfg.get("project", "igen-emergent-step1"), entity=cfg.get("entity"),
                     name=f"cw_mu4_{a.name}_{time.strftime('%m%d_%H%M')}", job_type="results", group="results",
                     config=vars(a))
    seen, logged = {}, {}

    def sweep(final=False):
        for d in map(Path, a.dirs):
            if not d.is_dir():
                continue
            for f in d.rglob("*"):
                if not (f.is_file() and f.suffix in SMALL):
                    continue
                mt = f.stat().st_mtime
                if seen.get(f) != mt or final:
                    seen[f] = mt
                    try:
                        run.save(str(f.resolve()), base_path=str(d.resolve().parent), policy="now")
                    except Exception as e:
                        print("save failed", f, e, flush=True)
            h = d / "history.json"
            if h.exists():
                try:
                    H = json.load(open(h))
                except Exception:
                    continue                                              # caught mid-write: next sweep
                for i, r in enumerate(H[logged.get(d, 0):]):
                    k = f"{d.name}/{r.get('task')}"
                    if "round" in r:
                        run.log({f"{k}/{m}": float(r[m]) for m in ("F_last", "fs_mean", "energy", "needy_frac", "wear",
                                                                    "deaths", "effort", "think", "calls", "call_needy",
                                                                    "call_sated", "heard") if m in r})
                    elif "track_last" in r:
                        run.log({f"{k}/track_last": float(r["track_last"]), f"{k}/track_think": float(r["think"])})
                logged[d] = len(H)

    while not os.path.exists(a.until):
        sweep(); time.sleep(a.every)
    sweep(final=True)
    art = wandb.Artifact(f"cw_mu4_{a.name}", type="sweep-results")
    for d in map(Path, a.dirs):
        for f in (d.rglob("*") if d.is_dir() else []):
            if f.is_file() and f.suffix in SMALL:
                art.add_file(str(f), name=f"{d.name}/{f.relative_to(d)}")
    run.log_artifact(art); run.finish()
    print("streamed and uploaded", a.name, flush=True)


if __name__ == "__main__":
    main()
