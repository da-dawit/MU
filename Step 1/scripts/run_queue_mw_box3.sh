#!/usr/bin/env bash
# The next box run (OBS 5.209, pre-registered): A the whole honest MU's ablation table, B generations, C ML45 through
# gates fixed in advance. On a box, from "Step 1"; launch_mw_box3.sh uploads the minds, models and earlier results into
# results/box3/{minds,models,prior}. Every test: honest training, learned motor skills, structure felt while acting.
#   A  PJ_act lives 7-9 (the whole: parent-taught, learned motor skills, the gut, insight, the jump); then for lives
#      0-9 PJ_gut (gut lesioned), PJ_noins (insight off), SJ (the child alone, with the jump)
#   B  generations: G3 (taught by G2 = P, seeds 5000+/6000+), then G4 (taught by G3, seeds 7000+/8000+); tested with G1
#      (= L) without the jump, through the lineage's models (L's)
#   C1 PJ_act against the old pipeline, ten lives, non-inferior at -0.03 -> ML45: PJ45, PJ45_gut, PJ45_noins, SJ45
#   C2 G3_act above P_act (CI above zero) -> G3_45 built (taught by P45) -> ML45 G3J45 (with the jump)
#   D  (OBS 5.210) structural analogy in the motor gut (MU_MOTOR_ANALOGY=1) on L2 (lives 0-9) and on the whole (PJA);
#      L3: L2's recipe rebuilt with the press's behind in 3D (MU_SIDE3D=1), lives 0-4, with and without analogy;
#      felt descent and seen clearance on L2 (lives 0-4)
#   C3 PJA_act above PJ_act (CI above zero) -> ML45 PJA45 (the whole with analogy; its lesion is C1's PJ45)
# Overrides (rehearsal): LIVES, LIVES45, LIVES5, GOALS, WORKERS, JOBS, DEV_TASKS, BUILD_TASKS, FINAL_TASKS, PE, NO_WB, PY,
# MW, FORCE_C1, FORCE_C2, FORCE_C3.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -f ~/.wandb_env ] && . ~/.wandb_env
PY=${PY:-/venv/main/bin/python}; MW=${MW:-/tmp/mw312/bin/python}
LIVES=${LIVES:-"0 1 2 3 4 5 6 7 8 9"}; LIVES45=${LIVES45:-"0 1 2 3 4"}; LIVES5=${LIVES5:-"0 1 2 3 4"}
GOALS=${GOALS:-20}; W=${WORKERS:-16}
J=${JOBS:-6}; PE=${PE:-10}
R=results; B3=$R/box3; M=$B3/minds; MO=$B3/models; P0=$B3/prior; D=$B3/dev; X=$B3/ml45; L=$B3/logs
mkdir -p $M $MO $P0 $D $X $L
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/box3_queue.log; }
mark() { touch "$R/box3_stage_$1.done"; log "stage $1 done"; }
PIDS=()
alive() { local n=0 p; for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill -0 "$p" 2>/dev/null && n=$((n + 1)); done; echo $n; }
pool() {    # run the commands of file $1, $J at once, each as soon as its marker exists (marker|command)
  local left next line mark_ cmd
  left=$(cat "$1")
  while [ -n "$left" ]; do
    next=""
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      mark_=${line%%|*}; cmd=${line#*|}
      if [ -f "${mark_%.ok}.failed" ]; then log "skipped (its mind failed): ${cmd:0:80}"; continue; fi
      if [ -f "$mark_" ] && [ "$(alive)" -lt "$J" ]; then bash -c "$cmd" & PIDS+=($!); else next="$next$line"$'\n'; fi
    done <<< "$left"
    left=$(printf "%s" "$next" | sed '/^$/d')
    [ -n "$left" ] && sleep 10
  done
  local p; for p in "${PIDS[@]:-}"; do [ -n "$p" ] && wait "$p" 2>/dev/null; done; PIDS=()
}
if [ ! -x "$MW" ]; then
  { command -v uv >/dev/null || pip install -q uv
    uv venv -q -p $PY --system-site-packages /tmp/mw312
    uv pip install -q --python $MW metaworld==3.1.1 packaging; } >> $R/box3_setup.log 2>&1
fi
$MW -c "import metaworld, mujoco, torch" >> $R/box3_setup.log 2>&1 || { log "setup FAILED"; mark MW; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/box3_setup.log 2>&1
[ "${NO_WB:-0}" = 1 ] || ( $PY scripts/wb_stream.py --name box3 --until $R/box3_stage_MW.done $B3 $R/box3_queue.log > $R/wb_stream_box3.txt 2>&1 & )
for f in $M/*.pkl; do [ -f "$f" ] && touch "${f%.pkl}.ok"; done             # what was uploaded is ready
mark setup
DT=${DEV_TASKS:+--tasks $DEV_TASKS}; BT=${BUILD_TASKS:+--train-tasks $BUILD_TASKS}
ACT="MU_HONEST=1 MU_STRUCTURE=act MU_MOTOR=learned"
scarce() {  # name parent playseed practiceseed train: a scarce child taught by a parent (OBS 5.192's recipe)
  env MU_HONEST=1 MU_MOTOR=learned MU_POKE_INNATE=0 MU_PLAY_TRIALS=1 MU_LIFT_TRIES=2 MU_POKE_REPEATS=0 \
    MU_PLAY_SEED=$3 MU_PRACTICE_SEED=$4 MU_PRACTICE_EPISODES=$PE MU_PARENT=$M/$2.pkl \
    $MW scripts/dev_eval_mw.py --train $5 $BT --build-only --mind $M/$1.pkl --out $L/build_$1.txt > $L/build_$1.log 2>&1 \
    && touch $M/$1.ok || { log "build $1 FAILED"; touch $M/$1.failed; }
}

# ---- B's builds start at once (single processes), G4 after its G3
for s in $LIVES; do
  ( if [ -f $M/P_s$s.ok ]; then scarce G3_s$s P_s$s $((5000 + 100 * s)) $((6000 + 100 * s)) dev; else touch $M/G3_s$s.failed; fi
    if [ -f $M/G3_s$s.ok ]; then scarce G4_s$s G3_s$s $((7000 + 100 * s)) $((8000 + 100 * s)) dev; else touch $M/G4_s$s.failed; fi ) &
done
for s in $LIVES5; do                            # D: L2's recipe with the press's behind in 3D (models: L2's)
  ( env MU_HONEST=1 MU_POKE_INNATE=1 MU_POKE_REPEATS=10 MU_PLAY_TRIALS=3 MU_MOTOR=learned MU_SIDE3D=1 \
      MU_PLAY_SEED=$((1000 + 100 * s)) MU_PRACTICE_SEED=$((2000 + 100 * s)) MU_PRACTICE_EPISODES=$PE \
      $MW scripts/dev_eval_mw.py --train dev $BT --build-only --mind $M/L3_s$s.pkl --out $L/build_L3_s$s.txt > $L/build_L3_s$s.log 2>&1 \
      && touch $M/L3_s$s.ok || { log "build L3_s$s FAILED"; touch $M/L3_s$s.failed; } ) &
done
log "builds: G3, G4 for lives $LIVES; L3 for lives $LIVES5"

# ---- A and B's tests, each as soon as its mind exists
JF=$B3/dev_jobs.txt; : > $JF
dev() {   # out mind models envs...
  local out=$1 mind=$2 mo=$3; shift 3
  echo "$M/$mind.ok|env $ACT $* $MW scripts/dev_eval_mw.py $DT --goals $GOALS --workers $W --mind $M/$mind.pkl --models $MO/$mo --out $D/$out.txt > $L/dev_$out.log 2>&1 || echo \$(date -u +%H:%M:%S) dev $out FAILED >> $R/box3_queue.log" >> $JF
}
for s in $LIVES; do
  [ -f $P0/PJ_act_s$s.txt ] || dev PJ_act_s$s P_s$s L_s$s MU_JUMP=1
  dev PJ_gut_act_s$s P_s$s L_s$s MU_JUMP=1 MU_LESION=gut
  dev PJ_noins_act_s$s P_s$s L_s$s MU_JUMP=1 MU_INSIGHT=0
  dev SJ_act_s$s S_s$s L_s$s MU_JUMP=1
  dev G1_act_s$s L_s$s L_s$s
  dev G3_act_s$s G3_s$s L_s$s
  dev G4_act_s$s G4_s$s L_s$s
  dev G3J_act_s$s G3_s$s L_s$s MU_JUMP=1
  [ -f $P0/L2_act_s$s.txt ] || dev L2_act_s$s L2_s$s L2_s$s                  # (D: L2, beside its analogy arm)
  dev L2A_act_s$s L2_s$s L2_s$s MU_MOTOR_ANALOGY=1
  dev PJA_act_s$s P_s$s L_s$s MU_JUMP=1 MU_MOTOR_ANALOGY=1
done
for s in $LIVES5; do
  dev L3_act_s$s L3_s$s L2_s$s MU_SIDE3D=1
  dev L3A_act_s$s L3_s$s L2_s$s MU_SIDE3D=1 MU_MOTOR_ANALOGY=1
  dev L2FD_act_s$s L2_s$s L2_s$s MU_FELT_DESCENT=1
  dev L2SC_act_s$s L2_s$s L2_s$s MU_SEEN_CLEAR=1
done
pool $JF
wait
cp $P0/*.txt $D/ 2>/dev/null                    # the earlier lives (PJ_act 0-6, P_act, base) beside the new ones
mark dev

# ---- the reports (all pre-registered comparisons)
rep() { $MW scripts/seeds_gate_mw.py --a "$D/$1_s*.txt" --b "$D/$2_s*.txt" > $B3/$3.txt 2>&1; }
rep PJ_gut_act PJ_act what_the_gut_buys; rep PJ_noins_act PJ_act what_insight_buys; rep P_act PJ_act what_the_jump_buys
rep SJ_act PJ_act what_the_parent_buys; rep base PJ_act PJ_vs_base
rep G1_act P_act G2_vs_G1; rep P_act G3_act G3_vs_G2; rep G3_act G4_act G4_vs_G3; rep G1_act G4_act G4_vs_G1
rep PJ_act G3J_act whole_G3_vs_G2
rep L2_act L2A_act what_motor_analogy_buys; rep PJ_act PJA_act what_motor_analogy_buys_whole
rep L2_act L3_act what_side3d_buys; rep L3_act L3A_act what_motor_analogy_buys_L3
rep L2_act L2FD_act what_felt_descent_buys; rep L2_act L2SC_act what_seen_clearance_buys

# ---- C: ML45 through the gates
T=${FINAL_TASKS:-$($MW -c "import metaworld.env_dict as E; print(','.join(E.ML45_V3['test']))")}
FJ=$B3/ml45_jobs.txt; : > $FJ
fin() {   # out mind models envs...
  local out=$1 mind=$2 mo=$3; shift 3
  echo "$M/$mind.ok|env $ACT $* $MW scripts/dev_eval_mw.py --tasks $T --goals 10 --workers $W --mind $M/$mind.pkl --models $MO/$mo --out $X/$out.txt > $L/ml45_$out.log 2>&1 || echo \$(date -u +%H:%M:%S) ml45 $out FAILED >> $R/box3_queue.log" >> $FJ
}
C1=0; C2=0; C3=0
$MW scripts/seeds_gate_mw.py --a "$D/base_s*.txt" --b "$D/PJ_act_s*.txt" --gate --margin 0.03 > $B3/gate_C1.txt 2>&1 && C1=1
$MW scripts/seeds_gate_mw.py --a "$D/P_act_s*.txt" --b "$D/G3_act_s*.txt" --gate > $B3/gate_C2.txt 2>&1 && C2=1
$MW scripts/seeds_gate_mw.py --a "$D/PJ_act_s*.txt" --b "$D/PJA_act_s*.txt" --gate > $B3/gate_C3.txt 2>&1 && C3=1
[ "${FORCE_C1:-0}" = 1 ] && C1=1; [ "${FORCE_C2:-0}" = 1 ] && C2=1; [ "${FORCE_C3:-0}" = 1 ] && C3=1   # (rehearsal only)
log "gate C3 (PJA_act above PJ_act): $C3 ($(tail -1 $B3/gate_C3.txt))"
log "gate C1 (PJ_act vs base, -0.03): $C1 ($(tail -1 $B3/gate_C1.txt))"
log "gate C2 (G3_act above P_act): $C2 ($(tail -1 $B3/gate_C2.txt))"
mark gate
if [ $C1 = 1 ]; then
  for s in $LIVES45; do
    fin PJ45_s$s P45_s$s L45_s$s MU_JUMP=1
    fin PJ45_gut_s$s P45_s$s L45_s$s MU_JUMP=1 MU_LESION=gut
    fin PJ45_noins_s$s P45_s$s L45_s$s MU_JUMP=1 MU_INSIGHT=0
    fin SJ45_s$s S45_s$s L45_s$s MU_JUMP=1
  done
fi
if [ $C2 = 1 ]; then
  for s in $LIVES45; do
    ( if [ -f $M/P45_s$s.ok ]; then scarce G3_45_s$s P45_s$s $((5000 + 100 * s)) $((6000 + 100 * s)) all; else touch $M/G3_45_s$s.failed; fi ) &
    fin G3J45_s$s G3_45_s$s L45_s$s MU_JUMP=1
  done
fi
if [ $C3 = 1 ]; then
  for s in $LIVES45; do fin PJA45_s$s P45_s$s L45_s$s MU_JUMP=1 MU_MOTOR_ANALOGY=1; done
fi
[ -s $FJ ] && pool $FJ
wait
if [ $C1 = 1 ]; then
  rx() { $MW scripts/seeds_gate_mw.py --a "$X/$1_s*.txt" --b "$X/$2_s*.txt" > $B3/$3.txt 2>&1; }
  rx PJ45_gut PJ45 ml45_what_the_gut_buys; rx PJ45_noins PJ45 ml45_what_insight_buys; rx SJ45 PJ45 ml45_what_the_parent_buys
  [ $C2 = 1 ] && rx PJ45 G3J45 ml45_G3_vs_PJ
  [ $C3 = 1 ] && rx PJ45 PJA45 ml45_what_motor_analogy_buys
fi
mark MW
