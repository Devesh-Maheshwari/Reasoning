#!/bin/bash
# Submit a multi-seed PPO batch on Qwen2.5-Math-1.5B-Instruct.
#
# WHY: the prof asked for more Qwen seeds to confirm that the quiz-budget
# behavior reliably emerges (and is not a single-seed artifact). We train
# the standard PPO variants — ppo-single and ppo-quiz — across 5 random
# seeds each. The length-penalty single variant (ppo-single-lp) is
# intentionally excluded (already covered by the overnight batch).
#
# Run from the CHTC head node:
#   cd ~/Dynamic_Reasoning/chtc
#   bash submit_seed_batch.sh
#
# Dry-run (print commands without submitting):
#   DRY_RUN=1 bash submit_seed_batch.sh
#
# Customize seeds via env var (space-separated):
#   SEEDS="1 2 3 4 5" bash submit_seed_batch.sh
#
# Include DeepSeek too (default: Qwen only, per prof's request):
#   INCLUDE_DS=1 bash submit_seed_batch.sh
#
# ─────────────────────────────────────────────────────────────────────────────
# RUN MATRIX
# ─────────────────────────────────────────────────────────────────────────────
#
# Default Qwen-only:  2 variants × 5 seeds = 10 jobs
# With INCLUDE_DS=1:  2 variants × 5 seeds × 2 models = 20 jobs
#
# Each job is ~3.5 h on an A100-80GB. With enough GPUs, all 10 jobs finish
# in ~4 h (overnight). Disk footprint after strip+KEEP_LAST=1:
#   ~13 GB per PPO tarball × 10 = ~130 GB on /staging.
#
# RUN_NAME pattern: <family>-ppo-<variant>-s<seed>
#   qwen-ppo-single-s42, qwen-ppo-single-s123, ..., qwen-ppo-quiz-s1024
#
# This pattern flows through chtc_ckpt_tar_basename → unique tarball per
# (variant, seed), so no checkpoint collisions on /staging.
#
# SEED CONFIG (verl Hydra overrides applied by train_ppo.sh):
#   actor_rollout_ref.actor.data_loader_seed=<seed>
#   actor_rollout_ref.actor.fsdp_config.seed=<seed>
#   critic.data_loader_seed=<seed>
#   critic.model.fsdp_config.seed=<seed>
#   PYTHONHASHSEED=<seed>            (env, for Python hash randomization)
# vLLM rollout sampling temp=1.0 inherits Python RNG state, so different
# seeds will also yield different rollouts.
#
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail
cd "$(dirname "$0")"

DRY_RUN="${DRY_RUN:-0}"
DATASET="${DATASET:-gsm8k}"
INCLUDE_DS="${INCLUDE_DS:-0}"

# 5 fixed seeds — change via env var if you want a different draw.
# Using fixed values (not $RANDOM) keeps the batch reproducible.
SEEDS="${SEEDS:-42 123 456 789 1024}"

QWEN="Qwen/Qwen2.5-Math-1.5B-Instruct"
DS="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

submit_ppo() {
    local run="$1" variant="$2" model="$3" seed="$4" lp="${5:-0}"
    local cmd="./submit_train_ppo.sh ${run} ${variant} 1 ${DATASET} ${lp} ${model} ${seed}"
    if [ "${DRY_RUN}" = "1" ]; then
        echo "[DRY] ${cmd}"
    else
        echo "[submit] ${cmd}"
        eval "${cmd}"
    fi
}

count=0
echo "============================================================"
echo "  Multi-seed PPO batch — Qwen ppo-single + ppo-quiz"
echo "  seeds:   ${SEEDS}"
echo "  dataset: ${DATASET}"
echo "  $(date)"
echo "============================================================"

submit_family() {
    local family_tag="$1" model_id="$2"
    echo ""
    echo "--- ${model_id} ---"
    for seed in ${SEEDS}; do
        submit_ppo  "${family_tag}-ppo-single-s${seed}"  single  "${model_id}"  "${seed}"
        count=$((count+1))
        submit_ppo  "${family_tag}-ppo-quiz-s${seed}"    quiz    "${model_id}"  "${seed}"
        count=$((count+1))
    done
}

submit_family qwen "${QWEN}"

if [ "${INCLUDE_DS}" = "1" ]; then
    submit_family ds "${DS}"
fi

echo ""
echo "============================================================"
echo "  Submitted ${count} jobs. Monitor with:"
echo "    condor_q"
echo "    watch -n 30 condor_q"
echo ""
echo "  Per-job logs:"
for seed in ${SEEDS}; do
    echo "    tail -f logs/qwen-ppo-single-s${seed}/job.out"
    echo "    tail -f logs/qwen-ppo-quiz-s${seed}/job.out"
done
if [ "${INCLUDE_DS}" = "1" ]; then
    for seed in ${SEEDS}; do
        echo "    tail -f logs/ds-ppo-single-s${seed}/job.out"
        echo "    tail -f logs/ds-ppo-quiz-s${seed}/job.out"
    done
fi
echo ""
echo "  Expected finish: ~$(date -d '+4 hours' 2>/dev/null || date -v+4H 2>/dev/null || echo '4 hours from now')"
echo "  Checkpoints will appear under /staging/${CHTC_USER:-\$CHTC_USER}/checkpoints/"
echo "============================================================"
