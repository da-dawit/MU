"""Push a results directory's small files (json, txt, log, yaml) to W&B as one artifact, so a box can be
released the moment it finishes without losing anything (OBS 5.23). Checkpoints/traces are left out.
Usage: python scripts/upload_results.py results/e39 e39"""
import sys
from pathlib import Path
import wandb, yaml

root, tag = Path(sys.argv[1]), sys.argv[2]
cfg = yaml.safe_load(open("configs/step1.yaml")).get("wandb", {})
run = wandb.init(project=cfg.get("project", "igen-emergent-step1"), entity=cfg.get("entity"), name=f"results_{tag}",
                 job_type="results", group="results")
art = wandb.Artifact(f"results_{tag}", type="sweep-results")
n = 0
for f in root.rglob("*"):
    if f.is_file() and f.suffix in (".json", ".txt", ".log", ".yaml"):
        art.add_file(str(f), name=str(f.relative_to(root))); n += 1
run.log_artifact(art); run.finish()
print(f"uploaded {n} files as artifact results_{tag}")
