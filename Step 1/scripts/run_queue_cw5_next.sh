#!/usr/bin/env bash
# The next box (OBS 5.121, 5.128): set up, smoke every changed path in minutes, then S2 and S3 together on a big box
# (run_queue_cw5_all.sh), or S2 alone on a smaller one.
#   smoke: a generation-0 life (8 robots, short episodes), a generation-1 life raised by it (the parent's watching,
#   answers and guiding hand), and the protocol test on its result (never yet run with MU v4 on a box)
#   bash scripts/run_queue_cw5_next.sh            (on the box, from "Step 1"; started by scripts/launch_cw5.sh)
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -f ~/.wandb_env ] && . ~/.wandb_env                    # W&B's key, set on the box only (never in the repo)
PY=/venv/main/bin/python
R=results; mkdir -p $R
log() { echo "$(date -u +%H:%M:%S) $*" >> $R/cw_queue5.log; }
mark() { touch "$R/cw_stage_$1.done"; log "stage $1 done"; }
[ -x /tmp/cw38/bin/python ] || bash scripts/check_causalworld.sh > $R/cw_setup.log 2>&1
/tmp/cw38/bin/python -c "import causal_world" || { log "CausalWorld setup FAILED"; mark NEXT; exit 1; }
$PY -c "import wandb, yaml" 2>/dev/null || uv pip install -q --python $PY wandb pyyaml >> $R/cw_setup.log 2>&1
nproc >> $R/cw_setup.log; lscpu | grep -E "Model name|MHz" >> $R/cw_setup.log   # the host CPU matters (OBS 5.110)
mark setup
B='{"synergy": true, "H": 24, "N": 400, "aim": "imagined", "approach_first": true, "tip_near": 0.02, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
MK='{"synergy": "grip", "H": 20, "aim": "grasp_low", "approach_first": true, "caution": 0.0, "feel_lr": 0.01, "feel_gain": 0.0, "k_plan": 3}'
BODY='{"delta0": 0.001, "k_m": 0.000665, "k_t": 0.00106, "phi_comfort": 1.67, "phi_ref": 1.67, "k_w": 0.0008}'
BT='{"pushing": {"k_f": 0.00484}, "picking": {"k_f": 0.10}}'
S=$R/cw_life5_smoke5
{ $PY scripts/cw_life5.py --smoke --tasks pushing,picking --out $S --body "$BODY" --body_task "$BT" \
      --mind_pushing "$B" --mind_picking "$MK" > $R/smoke5_g0.txt 2>&1 && \
  $PY scripts/cw_life5.py --smoke --tasks pushing,picking --out ${S}_g1 --parent $S --track_every 1 --body "$BODY" \
      --body_task "$BT" --mind_pushing "$B" --mind_picking "$MK" > $R/smoke5_g1.txt 2>&1 && \
  $PY scripts/cw_test5.py --life $S --task pushing --mind "$B" --arms emotion,z_mean --protocols P0 --final 8 --ep 40 \
      > $R/smoke5_test.txt 2>&1 && \
  $PY scripts/report_mu4.py --life ${S}_g1 --compare $S --min_len 10 --out ${S}_g1/report.txt > /dev/null 2>&1 && \
  $PY scripts/cw_rollouts5.py --life $S --task pushing --mind "$B" --protocols P0 --ep 40 > $R/smoke5_rollouts.txt 2>&1 && \
  $PY scripts/cw_pick_diag5.py --life $S --mind "$MK" --n 4 --ep 60 --arms reflex,fixed,hold_nobody --out $R/smoke5_pickdiag.json \
      > $R/smoke5_pickdiag.txt 2>&1; } \
  && mark smoke5 || { log "smoke FAILED (results/smoke5_*.txt)"; mark NEXT; exit 1; }
( timeout 300 $PY scripts/wb_stream.py --name smoke5 --until $R/cw_stage_smoke5.done $S ${S}_g1 --every 5 \
    > $R/wb_stream_smoke5.txt 2>&1 ) &                     # does W&B take files from this box? (the stream ends at once)
wait
grep -q "streamed and uploaded" $R/wb_stream_smoke5.txt || log "W&B stream FAILED: results stay on the box (pull them)"
if [ -f $R/cw_life_best/model.pt ]; then                   # the record pushing life (0.892, OBS 5.112) as GIFs
  $PY scripts/cw_rollouts2.py --model $R/cw_life_best/model.pt --out $R/cw_life_best/rollouts --mind "$B" \
      --task pushing > $R/cw_life_best/rollouts.txt 2>&1 && mark best_rollouts || log "best rollouts FAILED"
fi
CORES=$(nproc); MEM=$(free -g | awk '/^Mem:/ {print $2}')
if [ "$CORES" -ge 128 ] && [ "$MEM" -ge 250 ]; then        # enough for three overlapping lives (OBS 5.128)
  log "box of $CORES cores and $MEM GB: S2 and S3 together"; bash scripts/run_queue_cw5_all.sh
else
  log "box of $CORES cores and $MEM GB: S2 alone (S3 after it is judged)"; bash scripts/run_queue_cw5_s2.sh
fi
mark NEXT
