#!/bin/bash
# Eval sweep for the 12 GRPO checkpoints trained on math12k.
#
# Hypothesis being tested:
#   Quiz-format GRPO trains the model to compress reasoning. On a fixed
#   accuracy bar, does the quiz-trained policy use fewer tokens per question
#   than the single-trained / L1 baselines — and does that compression hold
#   when we change the response-length cap at eval time?
#
# Matrix (12 models × 3 eval configs = 36 jobs):
#   models  = {single, l1exact, l1max, quiz} × seeds {1, 2, 3}
#   configs = (single, RESP=1024), (quiz, RESP=1024), (quiz, RESP=2048)
#
# Result layout (per submitted run-name):
#   chtc/results/eval-<model-key>-on-<variant>-r<resp>/{
#       rollout_<variant>.parquet,
#       eval_<variant>.json,                  # overall accuracy
#       rollout_<variant>_metrics.json,       # length distribution + acc
#       rollout_<variant>_per_prompt.csv      # per-row: correct + resp_tokens
#   }
#
# Usage (from CHTC head node):
#   cd ~/Dynamic_Reasoning/chtc
#   bash submit_eval_grpo_math12k.sh                # submit all 36 + 3 base
#   DRY_RUN=1 bash submit_eval_grpo_math12k.sh      # print, don't submit
#   SEEDS="1 2"   bash submit_eval_grpo_math12k.sh  # subset of seeds
#   REWARDS="quiz single" bash submit_eval_grpo_math12k.sh  # subset of policies
#   SKIP_BASE=1   bash submit_eval_grpo_math12k.sh  # skip the 3 base-model evals
#   ONLY_BASE=1   bash submit_eval_grpo_math12k.sh  # ONLY the 3 base-model evals

set -euo pipefail
cd "$(dirname "$0")"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# shellcheck disable=SC1091
source .env
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/chtc_ckpt_tar_name.sh"

DRY_RUN="${DRY_RUN:-0}"
SEEDS="${SEEDS:-1 2 3}"
REWARDS="${REWARDS:-single l1exact l1max quiz}"
SKIP_BASE="${SKIP_BASE:-0}"
ONLY_BASE="${ONLY_BASE:-0}"
DATASET="math12k"
MODEL="Qwen/Qwen2.5-Math-1.5B-Instruct"

# Map reward key -> (train variant, l1_mode) used by chtc_ckpt_tar_basename.
# quiz is the only one trained with VARIANT=quiz; the rest are VARIANT=single.
train_variant_for() {
    case "$1" in
        quiz) echo single_disallowed; return 1 ;;  # unused, just defensive
        *) ;;
    esac
}

# Returns the tar basename for a given (reward, seed) pair.
tar_for() {
    local reward="$1" seed="$2"
    local variant l1_mode
    case "${reward}" in
        single)  variant="single"; l1_mode="off"   ;;
        l1exact) variant="single"; l1_mode="exact" ;;
        l1max)   variant="single"; l1_mode="max"   ;;
        quiz)    variant="quiz";   l1_mode="off"   ;;
        *) echo "unknown reward: ${reward}" >&2; return 1 ;;
    esac
    # run_name is the model-key the user used at training time.
    local run_name="grpo-${reward}-${DATASET}-s${seed}"
    chtc_ckpt_tar_basename grpo "${variant}" "${run_name}" "${DATASET}" "${MODEL}" 0 "${seed}" "${l1_mode}"
}

submit_one() {
    local model_key="$1" eval_variant="$2" resp_len="$3" tarball="$4"
    local run="eval-${model_key}-on-${eval_variant}-r${resp_len}"
    local cmd="./submit_eval.sh ${run} ${eval_variant} ${tarball} ${DATASET} ${resp_len}"
    if [ "${DRY_RUN}" = "1" ]; then
        echo "[DRY] ${cmd}"
        return
    fi
    # Idempotent: skip if metrics file already there.
    if [ -f "results/${run}/rollout_${eval_variant}_metrics.json" ]; then
        echo "[skip] ${run} (already done)"
        return
    fi
    echo "[submit] ${cmd}"
    eval "${cmd}"
}

echo "============================================================"
echo "  GRPO math12k eval sweep — 12 ckpts × 3 budgets = 36 jobs"
echo "  rewards: ${REWARDS}"
echo "  seeds:   ${SEEDS}"
echo "  dataset: ${DATASET}"
echo "  $(date)"
echo "============================================================"

count=0
missing=0

# Base-model evals: HF id, no checkpoint, no seed. 3 jobs.
if [ "${SKIP_BASE}" != "1" ]; then
    echo ""
    echo "--- base  ->  ${MODEL} (HF id, no checkpoint) ---"
    submit_one "base-${DATASET}" single 1024 "${MODEL}"; count=$((count+1))
    submit_one "base-${DATASET}" quiz   1024 "${MODEL}"; count=$((count+1))
    submit_one "base-${DATASET}" quiz   2048 "${MODEL}"; count=$((count+1))
fi

if [ "${ONLY_BASE}" = "1" ]; then
    echo ""
    echo "  ONLY_BASE=1 set; skipping the 36 trained-checkpoint evals."
else
    for reward in ${REWARDS}; do
        for seed in ${SEEDS}; do
            model_key="grpo-${reward}-${DATASET}-s${seed}"
            tarball="$(tar_for "${reward}" "${seed}")"
            echo ""
            echo "--- ${model_key}  ->  ${tarball} ---"

            # Visibility: warn if tarball isn't on /staging yet (don't block —
            # condor will fail per-job with a clear error and you can resubmit).
            if [ ! -f "/staging/${CHTC_USER}/checkpoints/${tarball}" ]; then
                echo "  [warn] tarball not found on /staging — job will fail at extract time"
                missing=$((missing+1))
            fi

            submit_one "${model_key}" single 1024 "${tarball}"; count=$((count+1))
            submit_one "${model_key}" quiz   1024 "${tarball}"; count=$((count+1))
            submit_one "${model_key}" quiz   2048 "${tarball}"; count=$((count+1))
        done
    done
fi

echo ""
echo "============================================================"
echo "  Dispatched ${count} jobs (missing tarballs: ${missing})."
echo "  Monitor:    condor_q  |  watch -n 30 'condor_q | grep eval-grpo-'"
echo ""
echo "  When all land, pull results:"
echo "    rsync -avz \${CHTC_USER:-\$CHTC_USER}@ap2001.chtc.wisc.edu:~/Dynamic_Reasoning/chtc/results/ ./chtc/results/"
echo ""
echo "  Aggregate accuracy + avg response tokens:"
echo "    python scripts/aggregate_evals.py --results-dir chtc/results \\"
echo "        --glob 'eval-grpo-*-math12k-*' --out results/grpo_math12k_sweep.csv"
echo "============================================================"
