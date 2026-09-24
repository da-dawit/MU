#!/usr/bin/env bash
# Runs ON the GPU box after the code is synced. Installs deps, verifies the world and the gates on CUDA.
# Usage (on the box): bash ~/igen_emergent/Step\ 1/scripts/remote_setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== box =="; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "no nvidia-smi"; nproc; free -g | head -2
# Vast.ai images keep the default Python env in /venv/main (see /etc/vast-agents-guide.md)
if [ -x /venv/main/bin/python ]; then PY=/venv/main/bin/python; else PY=$(command -v python3 || command -v python); fi
echo "== python: $PY $($PY --version) =="
if ! $PY -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  echo "torch with CUDA not found; installing"; $PY -m pip install -q torch --index-url https://download.pytorch.org/whl/cu124
fi
PKGS="numpy pyyaml gymnasium scikit-learn wandb"
if command -v uv >/dev/null; then uv pip install -q --python "$PY" $PKGS; else $PY -m pip install -q $PKGS; fi
$PY -c "import torch, numpy, yaml, gymnasium; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux rsync >/dev/null) || true
export PYTHONPATH="$(pwd)"
echo "== 1. world gate =="
$PY scripts/verify_world.py --envs 16 --steps 3000 --skip-calib | tail -3
echo "== 1b. world gate with the world ON CUDA =="
$PY scripts/verify_world.py --envs 16 --steps 3000 --skip-calib --device cuda | grep -E "mismatches|env_steps|GATE"
echo "== 2. agent gates + smoke on cuda =="
$PY scripts/smoke_test.py --envs 64 --gens 3 --updates 10 --methods emergent --device cuda 2>&1 | grep -v -i warning | grep -E "V1|V2|V3|GATES|emergent:|SMOKE"
echo "== 3. update timing at B=256 on cuda =="
$PY - <<'PYEOF'
import sys, time, torch, yaml
sys.path.insert(0, ".")
from step1.config import WorldConfig, default_config_path
from step1.world.batched import BatchedWorld
from step1.agent.child import ChildEmergent
raw = yaml.safe_load(open(default_config_path())); wcfg = WorldConfig.from_yaml(default_config_path())
world = BatchedWorld(wcfg, 256, seed=5); child = ChildEmergent(raw["child"], world, seed=5, rollout_len=128, device="cuda")
child.attach(world.reset(5)); child.update(world, 0.02, 1.0, 0.99)
t0 = time.time(); n = 3
for _ in range(n): child.update(world, 0.02, 1.0, 0.99)
dt = (time.time() - t0) / n
print(f"B=256 cuda: {dt:.2f} s/update -> one 6x150 run ~ {900*dt/60:.0f} min")
PYEOF
echo "REMOTE SETUP DONE"
