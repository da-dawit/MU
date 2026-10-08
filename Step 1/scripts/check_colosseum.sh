#!/usr/bin/env bash
# Feasibility of THE COLOSSEUM (Pumacay et al., RSS 2024; https://robot-colosseum.readthedocs.io/en/latest/installation.html)
# for MU (OBS 5.69): CoppeliaSim 4.1 + PyRep + RLBench at the commit COLOSSEUM requires + robot-colosseum, headless under
# Xvfb, in a SEPARATE venv. Time-boxed; prints where it gets to; never fails the queue.
set -u
W=/tmp/colosseum; mkdir -p $W; cd $W
( apt-get install -y -qq xvfb >/dev/null 2>&1 || (apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq xvfb >/dev/null 2>&1) ) && echo "COL xvfb ok" || echo "COL xvfb FAILED"
URL=https://downloads.coppeliarobotics.com/V4_1_0/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz
[ -d CoppeliaSim_Edu_V4_1_0_Ubuntu20_04 ] || { timeout 600 wget -q $URL && tar -xf CoppeliaSim_Edu_V4_1_0_Ubuntu20_04.tar.xz && echo "COL CoppeliaSim 4.1 ok" || echo "COL CoppeliaSim download FAILED ($URL)"; }
export COPPELIASIM_ROOT=$W/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}:$COPPELIASIM_ROOT QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
command -v uv >/dev/null || pip install -q uv
uv venv -q -p 3.10 $W/venv 2>&1 | tail -1
PY=$W/venv/bin/python
[ -d pyrep ] || git clone -q https://github.com/stepjam/PyRep.git pyrep
( cd pyrep && uv pip install -q --python $PY -r requirements.txt && uv pip install -q --python $PY . ) 2>&1 | tail -2 && echo "COL PyRep step done"
[ -d rlbench ] || { git clone -q https://github.com/stepjam/RLBench.git rlbench && (cd rlbench && git checkout -q 7c3f425f4a0b6b5ce001ba7246354eb3c70555be); }
( cd rlbench && uv pip install -q --python $PY -r requirements.txt && uv pip install -q --python $PY . ) 2>&1 | tail -2 && echo "COL RLBench step done"
[ -d robot-colosseum ] || git clone -q https://github.com/robot-colosseum/robot-colosseum.git
( cd robot-colosseum && uv pip install -q --python $PY -r requirements.txt && uv pip install -q --python $PY -e . ) 2>&1 | tail -2 && echo "COL colosseum step done"
Xvfb :99 -screen 0 1024x768x24 >/dev/null 2>&1 & XPID=$!; export DISPLAY=:99; sleep 2
timeout 600 $PY - <<'PYEOF' 2>&1 | tail -12
import time
t0 = time.time()
from rlbench.environment import Environment
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.observation_config import ObservationConfig
from rlbench.tasks import ReachTarget
env = Environment(MoveArmThenGripper(JointVelocity(), Discrete()), obs_config=ObservationConfig(), headless=True)
env.launch(); task = env.get_task(ReachTarget); desc, obs = task.reset()
print("COL RLBench ReachTarget reset ok", f"{time.time() - t0:.1f}s")
import colosseum; print("COL colosseum import ok", getattr(colosseum, "__file__", "?"))
env.shutdown()
PYEOF
kill $XPID 2>/dev/null
echo "COL check done"
