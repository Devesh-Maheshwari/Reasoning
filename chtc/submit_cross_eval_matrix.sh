#!/bin/bash
# Submit the full cross-eval matrix:
#   {base, ppo-single, ppo-quiz, grpo-single, grpo-quiz}  ×
#   {gsm8k, math12k, math500, svamp}                       ×
#   {single, quiz}
# = up to 5 × 4 × 2 = 40 eval jobs.
#
# Each finished job lands a per_prompt.csv + metrics.json + rollout
# parquet, which scripts/aggregate_evals.py rolls up into a single
# summary table.
#
# Skip a row by NOT defining the corresponding tarball var.
# Defaults below assume tarballs from chtc_ckpt_tar_name.sh (dataset +
# model slug in the basename). Override PPO_*_TAR / GRPO_*_TAR if yours differ.
#
# Usage:
#   ./submit_cross_eval_matrix.sh
# OR with overrides:
#   PPO_SINGLE_TAR=ppo-single-v2.tar.gz ./submit_cross_eval_matrix.sh

set -euo pipefail
cd "$(dirname "$0")"
# shellcheck disable=SC1091
source .env

# --- Model identities ---
BASE_HF="${BASE_HF:-Qwen/Qwen2.5-Math-1.5B-Instruct}"
_QW_SLUG="Qwen_Qwen2.5-Math-1.5B-Instruct"
PPO_SINGLE_TAR="${PPO_SINGLE_TAR:-ppo-single-scratch__gsm8k__${_QW_SLUG}.tar.gz}"
PPO_QUIZ_TAR="${PPO_QUIZ_TAR:-ppo-quiz-scratch__gsm8k__${_QW_SLUG}.tar.gz}"
GRPO_SINGLE_TAR="${GRPO_SINGLE_TAR:-grpo-single-scratch__gsm8k__${_QW_SLUG}.tar.gz}"
GRPO_QUIZ_TAR="${GRPO_QUIZ_TAR:-grpo-quiz-scratch__gsm8k__${_QW_SLUG}.tar.gz}"

# --- What to evaluate (override via env vars to subset) ---
DATASETS_DEFAULT="gsm8k math12k math500 svamp"
DATASETS="${DATASETS:-${DATASETS_DEFAULT}}"
VARIANTS_DEFAULT="single quiz"
VARIANTS="${VARIANTS:-${VARIANTS_DEFAULT}}"

declare -A MODELS
MODELS[base]="${BASE_HF}"
MODELS[ppo-single]="${PPO_SINGLE_TAR}"
MODELS[ppo-quiz]="${PPO_QUIZ_TAR}"
MODELS[grpo-single]="${GRPO_SINGLE_TAR}"
MODELS[grpo-quiz]="${GRPO_QUIZ_TAR}"

MODEL_KEYS_DEFAULT="base ppo-single ppo-quiz grpo-single grpo-quiz"
MODEL_KEYS="${MODEL_KEYS:-${MODEL_KEYS_DEFAULT}}"

DRY_RUN="${DRY_RUN:-0}"

submit_count=0
skip_count=0

for ds in ${DATASETS}; do
    for var in ${VARIANTS}; do
        for mk in ${MODEL_KEYS}; do
            mdl="${MODELS[${mk}]}"
            run_name="eval-${mk}-${ds}-${var}"
            cmd="./submit_eval.sh ${run_name} ${var} ${mdl} ${ds}"
            if [ "${DRY_RUN}" = "1" ]; then
                echo "[DRY] ${cmd}"
            else
                # Skip if results dir already has the metrics file (idempotent reruns)
                metrics_file="results/${run_name}/rollout_${var}_metrics.json"
                if [ -f "${metrics_file}" ]; then
                    echo "[skip] ${run_name}  (already done: ${metrics_file})"
                    skip_count=$((skip_count + 1))
                    continue
                fi
                echo "[submit] ${cmd}"
                eval "${cmd}"
                submit_count=$((submit_count + 1))
            fi
        done
    done
done

echo ""
echo "==> submitted: ${submit_count}    skipped (already done): ${skip_count}"
echo "    watch:  condor_q -nobatch | grep eval-"
echo "    once jobs land, aggregate with:"
echo "      python ../scripts/aggregate_evals.py --results-dir results --out ../results/cross_eval_summary.csv"
