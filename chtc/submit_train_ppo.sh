#!/bin/bash
# Submit a verl PPO run to CHTC. Run from the head node.
#
# Usage:
#   ./submit_train_ppo.sh <run-name> <single|quiz> [n-gpus] [dataset] [lp-alpha] [model] [seed] [l1-mode]
#
#   run-name   identifier for this run (e.g. "lp-gsm8k")
#   variant    single | quiz
#   n-gpus     1 (default for 1.5B)
#   dataset    gsm8k | math12k | math500 | svamp   (default: gsm8k)
#   lp-alpha   0 (default) = standard correctness reward.
#              >0 = length-penalized reward (single_lp.py / quiz_lp.py).
#   model      HuggingFace model id or local path
#              (default: Qwen/Qwen2.5-Math-1.5B-Instruct)
#   seed       data-loader / FSDP seed for verl (default: 42 = verl's default).
#              Use distinct seeds to get multiple independent training runs
#              for confidence intervals (see submit_seed_batch.sh).
#   l1-mode    off (default) | exact | max — selects the L1-paper reward.
#              When != off, train script routes to /staging/.../<dataset>_l1/
#              parquets (must be built with --l1-augment first).
#
# Example — fire the §5.5 length-penalty PPO baseline:
#   ./submit_train_ppo.sh lp-gsm8k single 1 gsm8k 1.0
# Example — same but with Llama-3.2-1B:
#   ./submit_train_ppo.sh lp-gsm8k-llama single 1 gsm8k 1.0 meta-llama/Llama-3.2-1B-Instruct
# Example — same standard PPO with seed=123:
#   ./submit_train_ppo.sh qwen-ppo-single-s123 single 1 gsm8k 0 Qwen/Qwen2.5-Math-1.5B-Instruct 123

set -euo pipefail
cd "$(dirname "$0")"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# shellcheck disable=SC1091
source .env
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/chtc_ckpt_tar_name.sh"

RUN_NAME="${1:?usage: $0 <run-name> <single|quiz> [n-gpus] [dataset] [lp-alpha] [model] [seed] [l1-mode]}"
VARIANT="${2:?usage: $0 <run-name> <single|quiz> [n-gpus] [dataset] [lp-alpha] [model] [seed] [l1-mode]}"
N_GPUS="${3:-1}"
DATASET="${4:-${DATASET:-gsm8k}}"
LP_ALPHA="${5:-${LP_ALPHA:-0}}"
MODEL="${6:-${MODEL:-Qwen/Qwen2.5-Math-1.5B-Instruct}}"
SEED="${7:-${SEED:-42}}"
L1_MODE="${8:-${L1_MODE:-off}}"
# GPU memory floor (MiB) for require_gpus in train_ppo.sub. Default 40000
# (40GB) keeps 1.5B scheduling unchanged; larger models (Gemma-2, Llama-3.2-3B)
# set GPU_MEM_MB=80000 to require an 80GB card (avoids 40GB OOM at ref-logprob).
GPU_MEM_MB="${GPU_MEM_MB:-40000}"
# CPU scales with n_gpus, same 4/GPU ratio as submit_train_grpo.sh. Without
# this the .sub falls back to its own default and Condor lands on 1 CPU, which
# starves Ray/FSDP/vLLM plus the reward-scoring pool.
REQUEST_CPUS="${REQUEST_CPUS:-$((4 * N_GPUS))}"
# Host memory mirrors submit_train_grpo.sh's formula (120GB base for fixed
# Ray/dashboard/idle-worker overhead, plus a per-GPU increment for one more
# WorkerDict + vLLM engine pair) with the per-GPU term bumped +5GB over GRPO's
# to cover PPO's critic — another FSDP-sharded model + optimizer state
# colocated per GPU. As with GRPO, the 40GB tier gets the larger increment
# because FSDP CPU-offload puts Adam's fp32 state on host RAM there.
# Neither PPO number is measured live; GRPO's 80GB-tier figure is (75.5GB RSS
# at N_GPUS=2). Verify before trusting for a larger model or many GPUs.
if [ "${GPU_MEM_MB}" -ge 80000 ]; then
    REQUEST_MEMORY_GB="${REQUEST_MEMORY_GB:-$((120 + 20 * N_GPUS))}"
else
    REQUEST_MEMORY_GB="${REQUEST_MEMORY_GB:-$((120 + 40 * N_GPUS))}"
fi

case "${VARIANT}" in single|quiz) ;; *) echo "ERROR: variant must be single|quiz"; exit 1 ;; esac
case "${L1_MODE}" in off|exact|max) ;; *) echo "ERROR: L1_MODE must be off|exact|max"; exit 1 ;; esac

RUN_DIR="results/${RUN_NAME}"
LOG_DIR="logs/${RUN_NAME}"
mkdir -p "${RUN_DIR}" "${LOG_DIR}"

cp .env         "${RUN_DIR}/.env"
cp train_ppo.sh "${RUN_DIR}/train_ppo.sh"
cp "${SCRIPT_DIR}/chtc_ckpt_tar_name.sh" "${RUN_DIR}/chtc_ckpt_tar_name.sh"

condor_submit train_ppo.sub \
    results_dir="${RUN_DIR}" \
    log_dir="${LOG_DIR}" \
    variant="${VARIANT}" \
    dataset="${DATASET}" \
    lp_alpha="${LP_ALPHA}" \
    n_gpus="${N_GPUS}" \
    run_name="${RUN_NAME}" \
    model="${MODEL}" \
    seed="${SEED}" \
    l1_mode="${L1_MODE}" \
    gpu_mem_mb="${GPU_MEM_MB}" \
    req_cpus="${REQUEST_CPUS}" \
    mem_gb="${REQUEST_MEMORY_GB}"

echo ""
echo "==> submitted PPO ${VARIANT} on ${DATASET}."
echo "    run-name:   ${RUN_NAME}"
echo "    dataset:    ${DATASET}"
echo "    lp_alpha:   ${LP_ALPHA}"
echo "    model:      ${MODEL}"
echo "    seed:       ${SEED}"
echo "    l1_mode:    ${L1_MODE}"
echo "    n_gpus:     ${N_GPUS}"
echo "    gpu_mem_mb: ${GPU_MEM_MB}"
echo "    cpus/mem:   ${REQUEST_CPUS} cpus / ${REQUEST_MEMORY_GB}GB"
if [ "${L1_MODE}" != "off" ]; then
    echo "    reward:     L1-${L1_MODE} (arxiv 2503.04697)"
elif awk -v a="${LP_ALPHA}" 'BEGIN { exit !(a+0 > 0) }'; then
    echo "    reward:     length-penalized (§5.5 baseline)"
else
    echo "    reward:     standard correctness"
fi
echo "    watch:      condor_q  /  tail -f $(pwd)/${LOG_DIR}/job.out"
echo "    checkpoint: /staging/${CHTC_USER}/checkpoints/$(chtc_ckpt_tar_basename ppo "${VARIANT}" "${RUN_NAME}" "${DATASET}" "${MODEL}" "${LP_ALPHA}" "${SEED}" "${L1_MODE}")"
