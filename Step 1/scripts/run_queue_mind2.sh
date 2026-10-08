#!/usr/bin/env bash
# NEXT BOX (OBS 5.71-5.72): (1) WORDS GROUNDED IN FEELING — the words test, 3 arms x fresh seeds 180-199 (report_words.py
# W1-W3); (2) the CHANGING WORLD again with the touch + vigilance mind (mu2e6), every agent re-run on brand-new seeds 200-209
# (report_nonstat.py N1-N4 with MU = mu2e6; mu2e9 rides along); (3) a stable-world check of mu2e6 and mu2e9 (+ the law across
# kinds + no futile attempts, OBS 5.74) on the suite's seeds 150-159, plus grasp 160-169 (report_law.py L1-L3); (4) MORE
# STANDARD BASELINES (OBS 5.75) on the suite's protocol and seeds 150-159: episodic control (mfec) and SB3 SAC / DQN / A2C /
# recurrent PPO (report_baselines2.py B1-B3, run locally after the pull: it pairs with results/suite5_remote); (5) FROM
# PIXELS (OBS 5.76): a neural sense per task trained here first, then MU-2 (mu2e5) and the deep-RL baselines with --vision on
# seeds 150-159 (report_vision.py V1-V3; V1 locally). Vision never blocks the rest: if rendering or training fails, it is
# skipped and said so. (6) CLEAN EMOTION LESIONS (OBS 5.77): the final mind with only emotion removed (all of it, E1 only,
# without E2 / E3 / E4) in the changing world (200-209) and, for no emotion and no jump, the stable suite (150-159)
# (report_emolesion.py EL1-EL5; EL2 and EL5 pair with results/suite5_remote locally). (7) USING WHAT MU FEELS (OBS 5.78):
# mu2e11 in the stable suite (150-159; press's runs include a cold-room stream) and the changing world (report_feel.py F1-F3).
#   bash scripts/run_queue_mind2.sh [PAR_CPU=auto|N] [OUT=results/mind2]
set -uo pipefail
PAR_CPU="${1:-auto}"; OUT="${2:-results/mind2}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT"
PY=/venv/main/bin/python; [ -x $PY ] || PY=python
CORES=$(env -u OMP_NUM_THREADS nproc)
if [ "$PAR_CPU" = auto ]; then PAR_CPU=$(( CORES * 3 / 4 )); [ "$PAR_CPU" -gt 160 ] && PAR_CPU=160; [ "$PAR_CPU" -lt 2 ] && PAR_CPU=2; fi
banner() { echo; echo "=================== $* ==================="; date -u; }
echo "$CORES cores, $PAR_CPU jobs at a time"
$PY -m pip install -q "stable-baselines3>=2.3" "sb3-contrib>=2.3" PyOpenGL 2>&1 | tail -1
TASKS="grasp push twist press drawer"
NS_AGENTS="rl2 varibad ppo td3 sb3ppo sb3td3 mu2e6 mu2e9 mu2e11 mu2e5 mu2e_noemotion ladder oracle mu2e5_noemo mu2e5_onlyE1 mu2e5_noE2 mu2e5_noE3 mu2e5_noE4"
W_ARMS="mu2w_told mu2w_untold mu2w_ungrounded"
B2_AGENTS="mfec sb3sac sb3dqn sb3a2c sb3rppo"
V_AGENTS="mu2e5 ppo td3 rl2 varibad sb3ppo"
W_SEEDS="$(seq -s ' ' 180 199)"; NS_SEEDS="$(seq -s ' ' 200 209)"; ST_SEEDS="$(seq -s ' ' 150 159)"

banner "STAGE 1  gate (tiny)"
rm -rf /tmp/m2_smoke; mkdir -p /tmp/m2_smoke
for t in $TASKS; do
  for a in $NS_AGENTS; do
    ( WANDB_MODE=disabled $PY scripts/run_mubench.py --task $t --bench v2 --agents $a --seeds 99 --dev 4 --test 3 --change 4 --train 60 --online 60 --nonstat 20 --tag "$a" \
        --out /tmp/m2_smoke/$t/mubench > "/tmp/m2_smoke_${t}_$a.log" 2>&1 || echo "SMOKE-FAIL $t $a" ) &
  done
  wait
done
WANDB_MODE=disabled $PY - <<'PYEOF' > /tmp/m2_smoke_words.log 2>&1 || echo "SMOKE-FAIL words"
import sys; sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import run_mubench as R
from step1.mubench.env import FAMILIES_V2 as FAM, MUBenchEnv
R.ENV_CLS = MUBenchEnv
for arm in ("told", "untold", "ungrounded"):
    w = R.run_words(f"mu2w_{arm}", 99, FAM, 4, L0=30, child=20, alone=10, n_test=2); print(arm, w["first_broke"])
PYEOF
j=$(ls /tmp/m2_smoke/*/mubench/*.json 2>/dev/null | wc -l); need=$(( $(echo $TASKS | wc -w) * $(echo $NS_AGENTS | wc -w) ))
if [ "$j" -lt "$need" ] || grep -q Traceback /tmp/m2_smoke_words.log; then
  echo "STAGE 1 FAILED: $j/$need"; grep -l Traceback /tmp/m2_smoke_*.log; touch "$OUT/ABORTED"; exit 1
fi
NS_PERIOD=20 NS_MU=mu2e6 $PY scripts/report_nonstat.py /tmp/m2_smoke > /tmp/m2_smoke_report.txt 2>&1 || { echo "STAGE 1 FAILED: report_nonstat"; touch "$OUT/ABORTED"; exit 1; }
B2_OK=""                                                       # the new baselines: a failing one is dropped, not fatal
for a in $B2_AGENTS; do
  if WANDB_MODE=disabled $PY scripts/run_mubench.py --task press --bench v2 --agents $a --seeds 99 --dev 4 --test 3 --change 4 \
       --train 60 --online 60 --eval-curve --tag "$a" --out /tmp/m2_smoke_b2/press/mubench > "/tmp/m2_smoke_b2_$a.log" 2>&1; then
    B2_OK="$B2_OK $a"
  else echo "SMOKE-FAIL (dropped) $a"; tail -3 "/tmp/m2_smoke_b2_$a.log"; fi
done
echo "new baselines kept:$B2_OK"
# ---- vision (OBS 5.76): a headless OpenGL backend, the five encoders, one smoke run; any failure skips vision only
render_test() { MUJOCO_GL=$1 $PY -c "
import numpy as np
from step1.mubench.tasks import get_task; from step1.mubench.env import sample_object; from step1.mubench.vision import Camera
T = get_task('press', 'v2'); e = T.env(0); c = Camera('press', e); o = sample_object(T.families[0], np.random.default_rng(0))
e.reset(o); im = c.image(o); assert im.std() > 1, im.std(); print('render ok', im.shape)" > /tmp/m2_render_$1.log 2>&1; }
VISION_OK=0
for gl in egl osmesa; do if render_test $gl; then export MUJOCO_GL=$gl; VISION_OK=1; break; fi; done
if [ $VISION_OK = 0 ]; then
  (apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libosmesa6 libglu1-mesa) > /tmp/m2_apt.log 2>&1 || true
  for gl in egl osmesa; do if render_test $gl; then export MUJOCO_GL=$gl; VISION_OK=1; break; fi; done
fi
if [ $VISION_OK = 1 ]; then
  echo "vision: rendering with MUJOCO_GL=$MUJOCO_GL; training the five senses (2,000 renders x 40 epochs each)"
  mkdir -p "$OUT/vision_models"
  for t in $TASKS; do $PY -m step1.mubench.vision $t 2000 40 "$OUT/vision_models/$t.pt" > "$OUT/vision_train_$t.log" 2>&1 & done; wait
  for t in $TASKS; do [ -f "$OUT/vision_models/$t.pt" ] || { echo "vision: training failed on $t"; tail -3 "$OUT/vision_train_$t.log"; VISION_OK=0; }; done
fi
if [ $VISION_OK = 1 ]; then
  WANDB_MODE=disabled $PY scripts/run_mubench.py --task press --bench v2 --agents mu2e5 --seeds 99 --dev 4 --test 3 --change 4 \
    --train 60 --online 60 --vision "$OUT/vision_models/press.pt" --tag mu2e5 --out /tmp/m2_smoke_v/press/mubench > /tmp/m2_smoke_v.log 2>&1 \
    || { echo "vision: smoke run failed"; tail -3 /tmp/m2_smoke_v.log; VISION_OK=0; }
fi
[ $VISION_OK = 1 ] && echo "vision: READY" || { echo "vision: SKIPPED (see /tmp/m2_render_*.log)"; touch "$OUT/VISION_SKIPPED"; }
echo "STAGE 1 PASSED"

banner "STAGE 2  words + changing world + stable check"
Q=/tmp/qm2.txt; : > $Q
for a in $W_ARMS; do for s in $W_SEEDS; do echo "words grasp $a $s" >> $Q; done; done
for a in $NS_AGENTS; do for t in $TASKS; do for s in $NS_SEEDS; do echo "ns $t $a $s" >> $Q; done; done; done
for a in mu2e6 mu2e9 mu2e11; do
  for t in $TASKS; do for s in $ST_SEEDS; do echo "stable $t $a $s" >> $Q; done; done
  for s in $(seq 160 169); do echo "stable grasp $a $s" >> $Q; done
done
for a in $B2_OK mu2e5_noemo mu2e5_noE4; do for t in $TASKS; do for s in $ST_SEEDS; do echo "stable $t $a $s" >> $Q; done; done; done
if [ $VISION_OK = 1 ]; then for a in $V_AGENTS; do for t in $TASKS; do for s in $ST_SEEDS; do echo "vision $t $a $s" >> $Q; done; done; done; fi
cat > /tmp/qm2_run.sh <<RUN
#!/usr/bin/env bash
k=\$1; t=\$2; a=\$3; s=\$4
case \$k in
  words)  $PY scripts/run_mubench.py --task \$t --bench v2 --agents \$a --seeds \$s --tag "\$a" --out $OUT/words/mubench > "$OUT/words_\${a}_\$s.log" 2>&1 ;;
  ns)     $PY scripts/run_mubench.py --task \$t --bench v2 --agents \$a --seeds \$s --dev 60 --test 30 --change 40 --train 3000 --online 3000 --nonstat 500 --tag "\$a" --out $OUT/nonstat/\$t/mubench > "$OUT/ns_\${t}_\${a}_\$s.log" 2>&1 ;;
  stable) $PY scripts/run_mubench.py --task \$t --bench v2 --agents \$a --seeds \$s --dev 60 --test 30 --change 40 --train 3000 --online 3000 --eval-curve --tag "\$a" --out $OUT/stable/\$t/mubench > "$OUT/st_\${t}_\${a}_\$s.log" 2>&1 ;;
  vision) $PY scripts/run_mubench.py --task \$t --bench v2 --agents \$a --seeds \$s --dev 60 --test 30 --change 40 --train 3000 --online 3000 --eval-curve --vision "$OUT/vision_models/\$t.pt" --tag "\$a" --out $OUT/vision/\$t/mubench > "$OUT/vi_\${t}_\${a}_\$s.log" 2>&1 ;;
esac && echo "done \$k \$t \$a \$s" || echo "FAIL \$k \$t \$a \$s"
RUN
chmod +x /tmp/qm2_run.sh
echo "$(wc -l < $Q) jobs"
xargs -P "$PAR_CPU" -L 1 /tmp/qm2_run.sh < $Q
missing() { while read k t a s; do
    case $k in
      words)  [ -f "$OUT/words/mubench/mubench_${a}_seeds$s.json" ] || echo "$k $t $a $s" ;;
      ns)     [ -f "$OUT/nonstat/$t/mubench/mubench_${a}_seeds$s.json" ] || echo "$k $t $a $s" ;;
      stable) [ -f "$OUT/stable/$t/mubench/mubench_${a}_seeds$s.json" ] || echo "$k $t $a $s" ;;
      vision) [ -f "$OUT/vision/$t/mubench/mubench_${a}_seeds$s.json" ] || echo "$k $t $a $s" ;;
    esac; done < $Q; }
missing > /tmp/qm2_missing.txt
if [ -s /tmp/qm2_missing.txt ]; then banner "re-feeding $(wc -l < /tmp/qm2_missing.txt) missing jobs"; xargs -P 40 -L 1 /tmp/qm2_run.sh < /tmp/qm2_missing.txt; fi
banner "COMPLETENESS"
missing | sed 's/^/MISSING /'
banner "DONE — verdicts"
{ $PY scripts/report_words.py "$OUT/words"; echo; NS_MU=mu2e6 $PY scripts/report_nonstat.py "$OUT/nonstat"; echo
  $PY scripts/report_law.py "$OUT/stable"; echo; $PY scripts/report_emolesion.py "$OUT"; echo; $PY scripts/report_feel.py "$OUT"; echo; [ $VISION_OK = 1 ] && $PY scripts/report_vision.py "$OUT/vision"; } 2>&1 | tee "$OUT/verdict.txt"
$PY scripts/upload_results.py "$OUT" mind2 2>&1 | tail -2
touch $OUT/DONE
echo "pull with: bash scripts/watch_and_pull.sh <ip> <port> mind2"
