#!/bin/bash
# Submit Item 6: PPO on Qwen2.5 0.5B and 3B for:
#   - standard single
#   - standard quiz
#   - length-penalized single
#
# Run from any directory on the CHTC head node:
#   DRY_RUN=1 bash rebuttal/training_exp/submit_ppo_size_sweep.sh
#   bash rebuttal/training_exp/submit_ppo_size_sweep.sh
#
# Optional overrides:
#   DATASET=gsm8k          training dataset (default: gsm8k)
#   LP_ALPHA=0.3           length-penalty alpha (default: 0.3)
#   QWEN05_N_GPUS=1        GPU count for 0.5B jobs (default: 1)
#   QWEN3B_N_GPUS=2        GPU count for 3B jobs (default: 2)
#   QWEN05_GPU_MEM_MB=40000
#   QWEN3B_GPU_MEM_MB=80000

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CHTC_DIR="${REPO_ROOT}/chtc"

DRY_RUN="${DRY_RUN:-0}"
DATASET="${DATASET:-gsm8k}"
LP_ALPHA="${LP_ALPHA:-0.3}"
QWEN05_N_GPUS="${QWEN05_N_GPUS:-1}"
QWEN3B_N_GPUS="${QWEN3B_N_GPUS:-2}"
QWEN05_GPU_MEM_MB="${QWEN05_GPU_MEM_MB:-40000}"
QWEN3B_GPU_MEM_MB="${QWEN3B_GPU_MEM_MB:-80000}"

case "${DRY_RUN}" in
    0|1) ;;
    *) echo "ERROR: DRY_RUN must be 0 or 1"; exit 2 ;;
esac
if ! awk -v a="${LP_ALPHA}" 'BEGIN { exit !(a+0 > 0) }'; then
    echo "ERROR: LP_ALPHA must be greater than zero (got ${LP_ALPHA})"
    exit 2
fi

# Make the LP value visible in the run name so changing LP_ALPHA cannot merge
# logs/results with another sweep. Example: 0.3 -> 03.
LP_TAG="${LP_ALPHA//./}"

# prefix | model id | n_gpus | minimum GPU memory in MiB
MODELS=(
    "qwen05|Qwen/Qwen2.5-0.5B-Instruct|${QWEN05_N_GPUS}|${QWEN05_GPU_MEM_MB}"
    "qwen3b|Qwen/Qwen2.5-3B-Instruct|${QWEN3B_N_GPUS}|${QWEN3B_GPU_MEM_MB}"
)

submit_ppo() {
    local run_name="$1"
    local variant="$2"
    local n_gpus="$3"
    local lp_alpha="$4"
    local model="$5"
    local gpu_mem_mb="$6"
    local cmd=(
        env "GPU_MEM_MB=${gpu_mem_mb}"
        ./submit_train_ppo.sh
        "${run_name}" "${variant}" "${n_gpus}" "${DATASET}"
        "${lp_alpha}" "${model}"
    )

    if [ "${DRY_RUN}" = "1" ]; then
        printf '[DRY]'
        printf ' %q' "${cmd[@]}"
        printf '\n'
    else
        printf '[submit]'
        printf ' %q' "${cmd[@]}"
        printf '\n'
        (
            cd "${CHTC_DIR}"
            "${cmd[@]}"
        )
    fi
}

echo "Item 6 PPO size sweep: dataset=${DATASET}, lp_alpha=${LP_ALPHA}"
for entry in "${MODELS[@]}"; do
    IFS='|' read -r prefix model n_gpus gpu_mem_mb <<< "${entry}"
    submit_ppo "${prefix}-ppo-single" single "${n_gpus}" 0 "${model}" "${gpu_mem_mb}"
    submit_ppo "${prefix}-ppo-quiz" quiz "${n_gpus}" 0 "${model}" "${gpu_mem_mb}"
    submit_ppo \
        "${prefix}-ppo-single-lp${LP_TAG}" single "${n_gpus}" "${LP_ALPHA}" \
        "${model}" "${gpu_mem_mb}"
done
