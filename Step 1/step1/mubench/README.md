# MU-Bench

A suite of MuJoCo manipulation tasks in which **what matters cannot be seen**: mass, friction, fragility, heat,
tightness, stiffness, stuck-ness. Objects come in families. Their looks are visible and their physics hidden. Some
families look identical yet need opposite things, some are never seen in training, and the world can change.

MU-Bench was built for the MU project. MU is Dawit Chun's idea: robots that understand the world through their own
body, felt memory, emotion, a parent across generations, and the MU jump. Claude (Anthropic) implemented the benchmark.
**Physics engine:** [MuJoCo](https://mujoco.org). **The tasks, objects, scoring and protocols are this project's own**;
the simplifications are listed below so others can judge them.

## Tasks (one interface: `step1/mubench/tasks/__init__.py`)

| task | the action (level 3–30) | hidden | look-alikes with opposite needs | irreversible mistake | changed world |
|---|---|---|---|---|---|
| `grasp` | squeeze force of a two-finger grasp-and-lift | mass, friction, fragility, heat | full vs empty-glass jar; full vs empty can | crush | wet bricks (friction ×0.55) |
| `push` | push speed of a paddle | sliding friction | dry vs wet rubber puck | pushed off the table | wet table under steel/wood pucks (×0.4) |
| `twist` | twist torque on a screw lid | tightness, glass fragility | factory-sealed vs already-opened jar | crack | sticky threads (×2.2) |
| `press` | press force on a spring button | stiffness, fragility | real e-stop vs display dummy | break | cold mechanisms (×2) |
| `drawer` | pull force on a handle | stuck-ness, handle strength | stuck vs smooth antique | handle snaps | swollen wood (×2.3) |

Every task also has never-seen families (new looks that act like a known kind) and a gentle **probe** (the action at
level 3 as a test: "feel it first"). Calibration tables: [`tasks/CARDS.md`](tasks/CARDS.md). Each task's tests
(`scripts/test_task_<task>.py`, seconds) check, in simulation:
- the oracle succeeds on ≥ 98% of sampled objects;
- outcomes are monotone in the action level (short … success … broken);
- objects break exactly at their threshold;
- the probe separates each look-alike pair;
- the changed world moves the need as designed.

## The contract an agent implements

```python
agent.start_object(appearance)        # 8 numbers: shape one-hot (2), colour (3), size (3)
kind, F = agent.choose()              # ("probe", None) or ("grasp", level in [3, 30]); "call" asks a parent (MU-2)
agent.observe(kind, F, felt)          # felt: lifted, broke, slip, peak, pain, effort, heft, load, airborne
agent.end_object(success, attempts, probes)
```

Standard RL libraries use the Gymnasium wrapper `gym_env.MUBenchGym` (passes `gymnasium.utils.env_checker.check_env`):
- one episode = one object;
- discrete actions (probe + 7 levels), or continuous (level + probe gate).

Stable-Baselines3 PPO, TD3, SAC, DQN, A2C and recurrent PPO (sb3-contrib): `scripts/sb3_agents.py`. Episodic control
(MFEC, Blundell et al. 2016): `step1/mubench/baselines.py`.

## Protocols (`scripts/run_mubench.py`)

- **Online learning (AUC):** `--online 3000`. Every agent meets the same 3,000-object stream and learns as it goes; RL
  agents train on it. Reported: AUC@n, objects broken while learning, competence.
- **Standard RL evaluation curve:** `--eval-curve`. Frozen copies after 25 … 3,000 objects, scored on a fixed 60-object set.
- **Test streams after a development life:** familiar, look-alikes, never-seen, and the changed world (`--change 40`).
- **The changing world:** `--nonstat 500`. The stream switches between ordinary and changed every 500 objects.
- **Parent and child across generations:** `--dynasty 3 --life 1000 --leave 300`.

**Score per object:** success − 0.05 × attempts − 0.03 × probes (− the parent's attention cost in dynasties).
**Statistics:** paired bootstrap 95% CIs over seeds; predictions written in `docs/OBS.md` and the `report_*.py` docstrings
before each batch.

## Run it

```bash
cd "Step 1"; export PYTHONPATH=.
python scripts/test_task_push.py                                        # seconds
python scripts/run_mubench.py --task push --bench v2 --agents mu2e5 ppo oracle --seeds 0 1 \
    --online 3000 --eval-curve --change 40 --out results/demo
python scripts/report_suite.py results/demo_root                        # expects <root>/<task>/mubench/*.json
bash scripts/run_queue_suite5.sh                                        # the full suite on a many-core box
```

`step1/mubench/twin.py` is a physics-free twin of `grasp` (107/108 outcome agreement with MuJoCo), for debugging agent
logic in seconds. It is never used for claims.

## Known simplifications

- **Breaking is a threshold** on the measured or applied force, not simulated fracture.
- **grasp:**
  - every object collides as a box ("round" is appearance only);
  - heavy objects creep in long holds, so lift speed was dropped as an action (OBS 5.59);
  - the gentle squeeze can crush the lightest empty cans, which is a physics floor even for the oracle.
- **push, twist, press, drawer** use simple joints (dry friction, springs) and motors; contacts are off except in push.
  The hand is drawn, not simulated.
- **Perception is given** by default: the 8 appearance numbers stand in for a vision system; the felt signals stand in
  for touch and force sensing. `--vision` replaces the given looks for every agent with what a frozen neural sense makes
  of the object's rendered image (`step1/mubench/vision.py`, OBS 5.76).
- The deep-RL baselines in `step1/mubench/baselines.py` (PPO, TD3, RL², VariBAD, MFEC) are this project's
  implementations. Stable-Baselines3 PPO, TD3, SAC, DQN, A2C and recurrent PPO are included as standard references.

## Results so far

`docs/OBS.md` §5.65–5.69; figures in `figures/suite_final/` and `figures/robot_suite/` (rollout videos).
