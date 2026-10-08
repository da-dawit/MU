#!/usr/bin/env bash
# Runs LOCALLY. Deploy + verify + launch the whole queued programme on a fresh Vast.ai box.
#   bash "Step 1/scripts/remote_queue.sh" <ip> <port> [parallel=20] [user=root] [key=~/.ssh/vast_ed25519] [dir=igen_q]
# Registers W&B from the local netrc, verifies every changed file landed, then runs scripts/run_queue.sh
# inside tmux so it survives disconnects.
# A SECOND queue on a box that is still busy: SESSION=queue2 (its own tmux session; the default "queue" session would be
# KILLED and replaced) with its own dir, and WAIT_FOR=<remote results dir> to start only after that dir has DONE/ABORTED:
#   SESSION=queue2 WAIT_FOR="/root/igen_q/Step 1/results/b2" bash remote_queue.sh <ip> <port> auto root <key> igen_q2 <queue> <out>
set -euo pipefail
IP="$1"; PORT="${2:-22}"; PAR="${3:-auto}"; USER="${4:-root}"; KEY="${5:-$HOME/.ssh/vast_ed25519}"; RDIR="${6:-igen_q}"
QUEUE="${7:?give the queue script explicitly, e.g. run_queue_core.sh}"; QOUT="${8:?give the output dir, e.g. results/core}"
SESSION="${SESSION:-queue}"; WAIT_FOR="${WAIT_FOR:-}"
SSH="ssh -i $KEY -o IdentitiesOnly=yes -p $PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
HERE="$(cd "$(dirname "$0")/../.." && pwd)"          # igen_emergent/

echo "== 1/5 sync =="
rsync -az --delete -e "$SSH" \
  --exclude 'Step 1/results/' --exclude 'wandb/' --exclude '*.pt' --exclude '*.npz' \
  --exclude '__pycache__/' --exclude '.pytest_cache/' "$HERE/" "$USER@$IP:~/$RDIR/"

echo "== 2/5 deps + W&B =="
KEYV=$(awk '/api.wandb.ai/{f=1} f&&/password/{print $2; exit}' "$HOME/.netrc" 2>/dev/null || true)
[ -n "$KEYV" ] || { echo "W&B key not found in ~/.netrc — refusing to launch with logging silently off"; exit 1; }
$SSH "$USER@$IP" "bash -lc '
  PY=/venv/main/bin/python; [ -x \$PY ] || PY=python
  if command -v uv >/dev/null; then uv pip install -q --python \$PY numpy pyyaml gymnasium scikit-learn wandb mujoco;
  else \$PY -m pip install -q numpy pyyaml gymnasium scikit-learn wandb mujoco; fi
  \$PY -c \"import torch,numpy,yaml,gymnasium,sklearn,wandb,mujoco;print(\\\"deps ok\\\", torch.__version__, torch.cuda.is_available())\"
  ${KEYV:+/venv/main/bin/wandb login --relogin ${KEYV} >/dev/null 2>&1 && echo \"wandb registered\"}
'"

echo "== 3/5 verify the remote copy really has today's code =="
$SSH "$USER@$IP" "cd ~/$RDIR/'Step 1' && for pat in 'per_env' 'mu_variant' 'withdraw_after_gen' 'plan_max' 'b6_mu_variants' 'b11_occlusion' '_drive_true' 'set_ent_ceil' 'refusing to fall back' 'set_shaping' 'unc_in_view' 'washout' 'report_e38' 'run_family' 'upload_results' 'unc_mode' 'adapt_probe' 'keep_beliefs' 'plain_ppo' 'born_fresh' 'appraise' 'life_report' 'apply_tend' 'Carer' 'report_e42' 'poison' 'ParentMind' 'report_e43' 'social_expr' 'report_core' '_CORE_CHILD' 'binned' 'sham_' 'noninf' 'fast_gut' 'burned_once' 'report_diag' 'first_full' 'contacts_after_first' '_bayes_update' 'em_head' 'report_pem' 'pem_parallel' 'transfer_probe' 'run_probes' 'report_und' 'parallel_both' 'MUAgent' 'run_mu' 'report_mu' 'MUBenchEnv' 'PGBandit' 'report_mubench' 'MU2v0' 'beta_upper' 'airborne' 'haz_regime' 'Ladder' '_imagine' 'run_queue_v1' 'MU2v2' 'run_queue_v2' 'MU2v22' 'run_queue_v22' 'MU2v23' 'run_queue_v23' 'frozen_score' 'MU2v24' 'run_queue_v24' 'FAMILIES_V2' 'run_queue_b2' 'MU2E' 'run_queue_emo' 'report_emo' 'MU2EP' 'run_queue_mind' 'MU2EG' 'GrownParent' 'run_dynasty' 'run_queue_gen' 'report_gen' 'e1v2' '_e1v2_cases' 'get_task' 'TASK_NAMES' 'PushEnv' 'TwistEnv' 'PressEnv' 'DrawerEnv' 'run_queue_suite' 'report_suite' 'oracle_force' 'run_queue_suite2' '_case_verdict' 'ex_shock' 'blame_looks' 'feel_law' 'run_queue_suite5' 'mu2eg5' 'MUBenchGym' 'run_sb3' 'nonstat' 'report_nonstat' 'run_queue_nonstat' 'run_words' 'report_words' 'run_queue_mind2' 'touch_on' 'GLASS_BRICK'; do
    n=\$(grep -rl \"\$pat\" step1 scripts 2>/dev/null | wc -l); printf '  %-22s in %s files\n' \"\$pat\" \"\$n\"; [ \"\$n\" -gt 0 ] || { echo \"MISSING \$pat — aborting\"; exit 1; }
  done"

echo "== 4/5 launch in tmux =="
$SSH "$USER@$IP" "cd ~/$RDIR/'Step 1' && mkdir -p results && tmux kill-session -t $SESSION 2>/dev/null; tmux new-session -d -s $SESSION 'W=\"$WAIT_FOR\"; while [ -n \"\$W\" ] && [ ! -e \"\$W/DONE\" ] && [ ! -e \"\$W/ABORTED\" ]; do sleep 30; done; bash scripts/$QUEUE $PAR $QOUT 2>&1 | tee results/queue.log' && sleep 20 && tmux ls && echo launched"

echo "== 5/5 first status =="
$SSH "$USER@$IP" "cd ~/$RDIR/'Step 1' && tail -20 results/queue.log 2>/dev/null; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || true"
echo
echo "watch:  ssh -i $KEY -p $PORT $USER@$IP 'tail -f ~/$RDIR/\"Step 1\"/results/queue.log'"
