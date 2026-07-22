#!/bin/bash
# Submit a verl GRPO run to CHTC. Run from the head node.
#
# Usage:
#   ./submit_train_grpo.sh <run-name> <single|quiz> [n-gpus] [dataset] [model] [lp-alpha] [seed] [l1-mode]
#   DATASET=math500 ./submit_train_grpo.sh <run-name> <single|quiz>
#
#   run-name   identifier for this run (e.g. "grpo-single-v1")
#   variant    single → trains on /staging/$USER/datasets/<dataset>/single/{train,test}.parquet
#              quiz   → trains on /staging/$USER/datasets/<dataset>/quiz/{train,test}.parquet
#   n-gpus     1 (default for 1.5B)
#   dataset    gsm8k | math12k | math500 | svamp   (default: gsm8k)
#   model      HuggingFace model id or local path
#              (default: Qwen/Qwen2.5-Math-1.5B-Instruct)
#   lp-alpha   0 (default) = standard correctness reward.
#              >0 = length-penalized variant (single_lp.py / quiz_lp.py).
#   seed       data-loader / FSDP seed (default 42 = verl's built-in).
#              Use distinct values for multi-seed studies.
#   l1-mode    off (default) | exact | max — selects the L1-paper reward.
#              When != off, train script routes to /staging/.../<dataset>_l1/
#              parquets (must be built with --l1-augment first).
#
# Examples:
#   ./submit_train_grpo.sh grpo-single-s42 single 1 gsm8k Qwen/Qwen2.5-Math-1.5B-Instruct 0 42
#   ./submit_train_grpo.sh grpo-l1max-s42  single 1 gsm8k Qwen/Qwen2.5-Math-1.5B-Instruct 0 42 max

set -euo pipefail
cd "$(dirname "$0")"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# shellcheck disable=SC1091
source .env
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/chtc_ckpt_tar_name.sh"

RUN_NAME="${1:?usage: $0 <run-name> <single|quiz> [n-gpus] [dataset] [model] [lp-alpha] [seed] [l1-mode]}"
RUN_NAME="${RUN_NAME#"${RUN_NAME%%[![:space:]]*}"}"   # strip leading whitespace
RUN_NAME="${RUN_NAME%"${RUN_NAME##*[![:space:]]}"}"   # strip trailing whitespace
VARIANT="${2:?usage: $0 <run-name> <single|quiz> [n-gpus] [dataset] [model] [lp-alpha] [seed] [l1-mode]}"
N_GPUS="${3:-1}"
DATASET="${4:-${DATASET:-gsm8k}}"
MODEL="${5:-${MODEL:-Qwen/Qwen2.5-Math-1.5B-Instruct}}"
LP_ALPHA="${6:-${LP_ALPHA:-0}}"
SEED="${7:-${SEED:-42}}"
L1_MODE="${8:-${L1_MODE:-off}}"
# GPU memory floor (MiB) for require_gpus in train_grpo.sub. Default 40000
# (40GB) keeps 1.5B scheduling unchanged; larger models (Gemma-2, Llama-3.2-3B)
# set GPU_MEM_MB=80000 to require an 80GB card (avoids 40GB OOM at ref-logprob).
GPU_MEM_MB="${GPU_MEM_MB:-40000}"
# CPU scales with n_gpus: 4 cpus/GPU matches the real ratio on CHTC's A100
# nodes (verified: 8 CPUs present on a 2-GPU node) and measured live load
# (2 ray::WorkerDict cores near 100% + bursty reward-scoring sandboxes that
# spike to 100% for up to 10s on pathological inputs) comfortably fits.
REQUEST_CPUS="${REQUEST_CPUS:-$((4 * N_GPUS))}"
# Host memory is NOT simply proportional to n_gpus — it's dominated by
# whether FSDP CPU-offloads params/optimizer state, which only happens on the
# 40GB tier. Measured live (N_GPUS=2, 80GB tier, offload=false): full process
# tree (Ray infra + 2x WorkerDict + 8x RewardLoop + 8x AgentLoop + 2x vLLM
# engine pairs + ~100 idle Ray workers) totaled 75.5GB RSS — a flat 150*n_gpus
# was a large overestimate here. 120GB base covers fixed Ray/dashboard/idle-
# worker overhead; +15GB/GPU covers one more WorkerDict (FSDP shard) + one
# vLLM engine pair, giving ~2x headroom over the 75.5GB measurement (room for
# checkpoint-save spikes and Ray object-store growth over a full run).
# 40GB tier is NOT measured live — CPU-offload puts Adam's fp32 optimizer
# state (~2 moments + master weights, ~20GB/GPU for this 1.5B model) on host
# RAM on top of the same base, so it gets a larger per-GPU increment. Treat
# that number as a reasoned estimate until verified the same way.
if [ "${GPU_MEM_MB}" -ge 80000 ]; then
    REQUEST_MEMORY_GB="${REQUEST_MEMORY_GB:-$((120 + 15 * N_GPUS))}"
else
    REQUEST_MEMORY_GB="${REQUEST_MEMORY_GB:-$((120 + 35 * N_GPUS))}"
fi

case "${VARIANT}" in single|quiz) ;; *) echo "ERROR: variant must be single|quiz"; exit 1 ;; esac
case "${L1_MODE}" in off|exact|max) ;; *) echo "ERROR: L1_MODE must be off|exact|max"; exit 1 ;; esac

RUN_DIR="results/${RUN_NAME}"
LOG_DIR="logs/${RUN_NAME}"
mkdir -p "${RUN_DIR}" "${LOG_DIR}"

cp .env          "${RUN_DIR}/.env"
cp train_grpo.sh "${RUN_DIR}/train_grpo.sh"
cp "${SCRIPT_DIR}/chtc_ckpt_tar_name.sh" "${RUN_DIR}/chtc_ckpt_tar_name.sh"

condor_submit train_grpo.sub \
    results_dir="${RUN_DIR}" \
    log_dir="${LOG_DIR}" \
    variant="${VARIANT}" \
    dataset="${DATASET}" \
    n_gpus="${N_GPUS}" \
    run_name="${RUN_NAME}" \
    model="${MODEL}" \
    lp_alpha="${LP_ALPHA}" \
    seed="${SEED}" \
    l1_mode="${L1_MODE}" \
    gpu_mem_mb="${GPU_MEM_MB}" \
    request_cpus="${REQUEST_CPUS}" \
    mem_gb="${REQUEST_MEMORY_GB}"

echo ""
echo "==> submitted GRPO ${VARIANT} on ${DATASET}."
echo "    run-name:   ${RUN_NAME}"
echo "    dataset:    ${DATASET}"
echo "    model:      ${MODEL}"
echo "    lp_alpha:   ${LP_ALPHA}"
echo "    seed:       ${SEED}"
echo "    l1_mode:    ${L1_MODE}"
echo "    n_gpus:     ${N_GPUS}"
echo "    gpu_mem_mb: ${GPU_MEM_MB}"
echo "    cpus/mem:   ${REQUEST_CPUS} cpus / ${REQUEST_MEMORY_GB}GB"
if [ "${L1_MODE}" != "off" ]; then
    echo "    reward:     L1-${L1_MODE} (arxiv 2503.04697)"
elif awk -v a="${LP_ALPHA}" 'BEGIN { exit !(a+0 > 0) }'; then
    echo "    reward:     length-penalized"
else
    echo "    reward:     standard correctness"
fi
echo "    watch:      condor_q  /  tail -f $(pwd)/${LOG_DIR}/job.out"
echo "    checkpoint: /staging/${CHTC_USER}/checkpoints/$(chtc_ckpt_tar_basename grpo "${VARIANT}" "${RUN_NAME}" "${DATASET}" "${MODEL}" "${LP_ALPHA}" "${SEED}" "${L1_MODE}")"
