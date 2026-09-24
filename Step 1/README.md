# Step 1 — the grid world, the body, the four-module child, and the first emergence sweep

Scope of this step (milestone M1 of `../IDEA.md` §10). Nothing here is built yet; this
README is the contract.

## Deliverables
1. **World + body**, torch-batched, Gymnasium-wrapped, with a pure-Python reference
   implementation and a bit-exact check (ADR-E16). Property tests and calibration
   (random policy, scripted forager) logged in `../docs/OBS.md` §4.
2. **Four-module child** (perception, body model, mode/`z`, actor–critic) under the
   fixed body interface, recurrent PPO, parameter count printed and asserted < 1M.
3. **Sender gradient** into `z` with gates V1 (finite-difference), V2 (Monte-Carlo
   unbiasedness), V3 (loss isolation) passing — see `math/03_sender_gradient.md`.
4. **Smoke run** through the existing `igen_ppo` dynasty loop on the Mac (3 gens × 100
   updates, B=64).
5. **Sweep on Vast.ai**: pressures on vs P1 off; learned `z` vs telemetry parent;
   5 seeds; criteria C1–C4; isomorphic variants; novel-hazard test (capacity vs penalty).

## Go / no-go for Step 2
Go iff: world verified; V1–V3 pass; C3 (valence) passes with pressures on **and** fails
with vulnerability off. If C3 fails with pressures on in ≥ 4/5 seeds after the full
budget: stop, run the claim-11 check (is the learned value monotone in damage), and
diagnose before building anything on top.

## Reading order
`../IDEA.md` → `math/01..04` → `configs/step1.yaml` → `../docs/BENCHMARK.md`.

## Environment
Python from conda env `ml`: `/opt/homebrew/Caskroom/miniforge/base/envs/ml/bin/python`.
The package folder is `step1/` (no space) so it imports; run with `PYTHONPATH="Step 1"`.

## Running the first sweep on a rented GPU (Vast.ai / A100)

1. Machine: one A100 (or any 24 GB+ GPU), 8+ vCPUs, 32 GB RAM, Ubuntu with CUDA drivers. The
   world runs on CPU; only the networks use the GPU, so vCPUs matter as much as the GPU.
2. Setup:
   ```bash
   git clone <this repo> igen2 && cd igen2/igen_emergent
   pip install torch numpy pyyaml gymnasium          # torch with CUDA per the box's driver
   PYTHONPATH="Step 1" python "Step 1/scripts/verify_world.py" --skip-calib   # must print GATE: PASS
   PYTHONPATH="Step 1" python "Step 1/scripts/smoke_test.py" --gens 3 --updates 10 --methods emergent   # GATES: PASS
   ```
   Or, from the Mac, `bash scripts/remote_deploy.sh <ip> <port> root ~/.ssh/vast_ed25519 igen_v3` syncs the
   code and runs the gates on the box; `scripts/launch_sweep.sh` holds the arm list (edit `ARMS=`).
3. W&B: `export WANDB_API_KEY=...` (or `/venv/main/bin/wandb login`) on the box first; runs go to project `igen-emergent-step1`, one run per arm and seed. Without a key set `mode: offline` in the yaml and `wandb sync` later.
4. Launch (from `Step 1/`): `bash scripts/launch_sweep.sh 6 cuda results/sweep1`
   Six (arm, seed) processes at a time; each run is 6 generations × 150 updates at B=256.
   Expect roughly 40–60 min per run on an A100; 20 runs at 6-wide ≈ 3–4 h. Logs in
   `results/sweep1/logs/`. Re-running the same command resumes.
4. When it finishes: `results/sweep1/aggregate.json` and the printed table give, per arm,
   level and survival (mean ± std over seeds), C1–C5 pass counts, B3 life ratios on the
   isomorphic variants, and the B4 novel-contact drop. Copy `results/sweep1/` back and record
   the table in `../docs/OBS.md` §5 before anything else.

What decides Step 1 (README top): C3 and C5 pass with all pressures on and fail with
vulnerability off. Anything else is reported as what it is.
