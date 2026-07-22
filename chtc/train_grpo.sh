#!/bin/bash
# Execute-node script for a verl GRPO run.
#
# Same machinery handles BOTH single-question and quiz variants —
# the variant arg picks the dataset path, prompt/response budget, and
# the custom reward function.
#
# Required pre-staged files (build once on the head node, see chtc/README.md):
#   /staging/$CHTC_USER/datasets/<dataset>/single/{train,test}.parquet
#   /staging/$CHTC_USER/datasets/<dataset>/quiz/{train,test}.parquet
#
# Args:
#   $1   variant   "single" or "quiz"
#   $2   dataset   gsm8k | math12k | math500 | svamp   (default: gsm8k;
#                  also honored via DATASET env var)
#
# Steps:
#   1. CHTC env setup (USER, HOME, cache redirects, vllm CUDA fixup)
#   2. Untar repo from /staging
#   3. pip install -e .[gpu] + clone+install verl@v0.7.0
#   4. cp pre-staged parquets into the workspace
#   5. Launch verl's main_ppo with adv_estimator=grpo (bare CLI overrides)
#   6. Tar checkpoint to /staging

set -euo pipefail

# shellcheck disable=SC1091
source .env

VARIANT="${1:?usage: train_grpo.sh <single|quiz> [<dataset>] [<run_name>] [<model>] [<lp_alpha>] [<seed>] [<l1_mode>] [<n_gpus>] [<gpu_mem_mb>]}"
DATASET="${2:-${DATASET:-gsm8k}}"
RUN_NAME="${3:-scratch}"
RUN_NAME="${RUN_NAME#"${RUN_NAME%%[![:space:]]*}"}"   # strip leading whitespace
RUN_NAME="${RUN_NAME%"${RUN_NAME##*[![:space:]]}"}"   # strip trailing whitespace
MODEL_PATH="${4:-${MODEL:-Qwen/Qwen2.5-Math-1.5B-Instruct}}"
# Keep the original HF id/path for the tarball name — MODEL_PATH gets
# overwritten below with the resolved local snapshot path (Condor
# scratch-dir specific), which is meaningless in a checkpoint filename.
ORIG_MODEL_PATH="${MODEL_PATH}"
export LP_ALPHA="${5:-${LP_ALPHA:-0}}"
# Data-loader / FSDP seed. Default 42 = verl's built-in, so existing runs
# reproduce bit-for-bit when omitted. Pass distinct values for multi-seed
# confidence-interval studies.
SEED="${6:-${SEED:-42}}"
export PYTHONHASHSEED="${SEED}"
# L1 reward mode (from arxiv 2503.04697). off => use rewards/single.py
# (or single_lp.py if LP_ALPHA>0). exact => single_l1_exact.py (Eq 1).
# max   => single_l1_max.py  (Eq 2). L1 modes require parquets built with
# scripts/build_dataset.py --l1-augment (extra_info.n_gold present).
export L1_MODE="${7:-${L1_MODE:-off}}"
# GPU topology knobs — pure systems/scheduling parameters. They change how
# the (locked) global batch and reward math are split and offloaded across
# GPU memory; they never change the computation itself, so they carry no
# reproducibility risk against prior single-GPU runs.
#   n-gpus      how many GPUs on this node verl's FSDP/vLLM workers span
#               (default 1, matching every historical run).
#   gpu-mem-mb  per-GPU memory floor, used to pick the offload/micro-batch/
#               vLLM-KV-cache tier below (40GB vs 80GB class cards).
N_GPUS="${8:-${N_GPUS:-1}}"
GPU_MEM_MB="${9:-${GPU_MEM_MB:-40000}}"
case "${VARIANT}" in single|quiz) ;; *) echo "ERROR: variant must be single|quiz"; exit 1 ;; esac
case "${L1_MODE}" in off|exact|max) ;; *) echo "ERROR: L1_MODE must be off|exact|max"; exit 1 ;; esac
if [ "${L1_MODE}" != "off" ] && [ "${VARIANT}" != "single" ]; then
    echo "ERROR: L1_MODE=${L1_MODE} only supported for VARIANT=single (paper is single-only)."
    exit 1
fi
case "${N_GPUS}" in ''|*[!0-9]*) echo "ERROR: n_gpus must be a positive integer, got '${N_GPUS}'"; exit 1 ;; esac
[ "${N_GPUS}" -ge 1 ] || { echo "ERROR: n_gpus must be >= 1, got ${N_GPUS}"; exit 1; }

export USER="${CHTC_USER:-runner}"
export LOGNAME="${USER}"

INITIAL_PWD=$(pwd)
echo "INITIAL_PWD: ${INITIAL_PWD}"
echo "RUN_NAME:    ${RUN_NAME}"
echo "VARIANT:     ${VARIANT}"
echo "DATASET:     ${DATASET}"
echo "MODEL_PATH:  ${MODEL_PATH}"
echo "LP_ALPHA:    ${LP_ALPHA}"
echo "SEED:        ${SEED}"
echo "L1_MODE:     ${L1_MODE}"
echo "N_GPUS:      ${N_GPUS}"
echo "GPU_MEM_MB:  ${GPU_MEM_MB}"

export HOME=$_CONDOR_SCRATCH_DIR
export HF_HOME=$_CONDOR_SCRATCH_DIR/hf_home
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export HF_MODULES_CACHE=$HF_HOME/modules
export TORCHINDUCTOR_CACHE_DIR=$_CONDOR_SCRATCH_DIR/torch_cache
export XDG_CACHE_HOME=$_CONDOR_SCRATCH_DIR/xdg_cache
export WANDB_DIR=$_CONDOR_SCRATCH_DIR/wandb
export RAY_TMPDIR=/tmp/ray_$USER

# ---- GPU UUID -> numeric index mapping ----------------------------------
# HTCondor hands us UUID-form device(s), e.g. "GPU-516b...,GPU-0d4d...".
# vLLM/Ray choke on UUID-form CUDA_VISIBLE_DEVICES, so remap to ordinals.
# IMPORTANT: the ordinal for each UUID must come from an explicit
# nvidia-smi lookup, NOT from position in the list — HTCondor's assignment
# order is not guaranteed to match nvidia-smi's index order, so substituting
# "0,1,...,N-1" positionally can silently point at the wrong physical GPU
# on a shared node (one not actually isolated for this job).
export CUDA_DEVICE_ORDER=PCI_BUS_ID
ORIGINAL_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
if [[ -z "${ORIGINAL_CUDA_VISIBLE_DEVICES}" ]]; then
    echo "ERROR: CUDA_VISIBLE_DEVICES is empty; HTCondor did not expose any GPU."
    exit 1
fi
if [[ "${ORIGINAL_CUDA_VISIBLE_DEVICES}" =~ ^(GPU-|MIG-) ]]; then
    echo "[info] Condor GPU allocation: ${ORIGINAL_CUDA_VISIBLE_DEVICES}"
    CUDA_VISIBLE_DEVICES="$(ORIGINAL_CUDA_VISIBLE_DEVICES="${ORIGINAL_CUDA_VISIBLE_DEVICES}" python - <<'PYGPU'
import os
import subprocess

assigned = [i.strip() for i in os.environ["ORIGINAL_CUDA_VISIBLE_DEVICES"].split(",") if i.strip()]
if any(item.startswith("MIG-") for item in assigned):
    raise RuntimeError("MIG UUIDs assigned; only full-GPU UUID translation is supported.")

raw = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"], text=True,
)
uuid_to_index = {}
for line in raw.splitlines():
    index, uuid = [part.strip() for part in line.split(",", 1)]
    uuid_to_index[uuid] = index

numeric = []
for device in assigned:
    matches = [idx for uuid, idx in uuid_to_index.items() if uuid == device or uuid.startswith(device)]
    if len(matches) != 1:
        raise RuntimeError(f"Could not uniquely map assigned GPU {device!r}. Mapping: {uuid_to_index}")
    numeric.append(matches[0])
print(",".join(numeric))
PYGPU
)"
    export CUDA_VISIBLE_DEVICES
    echo "[info] numeric CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
else
    echo "[info] numeric CUDA_VISIBLE_DEVICES already provided: ${CUDA_VISIBLE_DEVICES}"
fi
IFS=',' read -r -a GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
ACTUAL_N_GPUS="${#GPU_LIST[@]}"
(( ACTUAL_N_GPUS >= 1 )) || { echo "ERROR: failed to determine the number of assigned GPUs."; exit 1; }
echo "[info] ACTUAL_N_GPUS=${ACTUAL_N_GPUS}"

# N_GPUS (the requested arg, used by submit_train_grpo.sh for request_gpus)
# must match what HTCondor actually handed us. ACTUAL_N_GPUS — not N_GPUS —
# is what drives every verl flag below, since it's derived from ground
# truth every time and can't drift out of sync with the real allocation.
if [ "${N_GPUS}" -ne "${ACTUAL_N_GPUS}" ]; then
    echo "ERROR: n_gpus arg=${N_GPUS} but HTCondor assigned ${ACTUAL_N_GPUS} GPU(s) (${ORIGINAL_CUDA_VISIBLE_DEVICES})."
    exit 1
fi
N_GPUS="${ACTUAL_N_GPUS}"

export VLLM_USAGE_DISABLE=1
export OUTLINES_CACHE_DIR=/tmp/.outlines

# Ray miscounts available memory inside the verl container (it sees ~80GB
# regardless of HTCondor's request_memory cgroup limit). Without this,
# Ray's monitor preemptively kills workers at 95% of 80GB = 76GB, even
# with plenty of headroom. Disable Ray's preemptive monitor; the OS OOM
# killer + HTCondor's cgroup remain the real safety net.
export RAY_memory_monitor_refresh_ms=0
export RAY_memory_usage_threshold=0.99

REPO=Dynamic_Reasoning
echo "==> fetching code from /staging/${CHTC_USER}/${REPO}.tar.gz"
cp "/staging/${CHTC_USER}/${REPO}.tar.gz" .
tar -xzf "${REPO}.tar.gz"; rm "${REPO}.tar.gz"
cd "${REPO}"

echo "==> pip install -e .[gpu]"
pip install -e ".[gpu]" --quiet

echo "==> cloning + installing verl@v0.7.0"
if [ ! -d "verl" ]; then
    git clone https://github.com/verl-project/verl.git -b v0.7.0
fi
pip install -e verl --quiet
# verl@v0.7.0 drops the math-verify pypi package from its env; reinstall so
# our reward fns get LaTeX-aware scoring instead of falling back to numeric-only.
pip install "math-verify>=0.5" --quiet

# NOTE (July 2026): the "patch math-verify timeout" block that lived here was
# REMOVED. It made math-verify's signal-based timeout a no-op off the main
# thread to fix silent 0.0 scores in verl's threaded reward loop — but that
# deleted the only guardrail against unbounded sympy evaluation of model
# outputs (\boxed{2^{2^{...}}}, huge exponents, factorials), the root cause
# of the math12k OOM ("Docker job has gone over memory limit") and frozen
# 24h-hold jobs. Reward scoring now runs process-isolated with the stock
# timeouts intact in src/dynamic_reasoning/rewards/_mv_safe.py (see its
# docstring). Pathological model outputs appear in job.out as
# "[mv-safe] TIMEOUT/SLOW/MEMBOMB ..." lines with the offending expression,
# and are scored 0.

# # --- Patch math-verify: its `timeout()` decorator uses signal.alarm(), which
# # only works on the main thread. verl calls reward scoring via asyncio's
# # thread pool (verl/experimental/reward_loop/reward_manager/*.py), so every
# # real training call hits `ValueError: signal only works in main thread of
# # the main interpreter` — silently swallowed by verl's own bare `except
# # Exception: pass` in verl/utils/reward_score/math_verify.py, defaulting
# # every math_verify score to 0.0 regardless of correctness. Confirmed live:
# # val-core/math12k/acc@1 went 0.498 -> 0.74 after this patch. Skip the timer
# # off-main-thread instead of crashing. Idempotent (safe to re-run).
# echo "==> patching math-verify utils.timeout (thread-safe: skip signal.alarm off main thread)"
# python - <<'PY'
# import pathlib
# import re
# import math_verify
# p = pathlib.Path(math_verify.__file__).parent / "utils.py"
# if not p.exists():
#     print("    WARNING: math_verify/utils.py not found; skipping")
# else:
#     s = p.read_text()
#     if "FIX_THREAD_SAFE" in s:
#         print("    already patched")
#     else:
#         pattern = re.compile(r'^([ \t]*)old_handler = signal\.getsignal\(signal\.SIGALRM\)', re.MULTILINE)
#         m = pattern.search(s)
#         if not m:
#             print("    WARNING: expected anchor line not found; skipping")
#         else:
#             indent = m.group(1)
#             insert = (
#                 f"{indent}import threading  # FIX_THREAD_SAFE\n"
#                 f"{indent}if threading.current_thread() is not threading.main_thread():\n"
#                 f"{indent}    # signal.alarm only works in the main thread; Ray's reward\n"
#                 f"{indent}    # workers run in worker threads, so skip the timeout entirely\n"
#                 f"{indent}    # instead of raising ValueError on every call.\n"
#                 f"{indent}    return func(*args, **kwargs)\n"
#             )
#             s = pattern.sub(insert + m.group(0), s, count=1)
#             p.write_text(s)
#             print("    patched")
# PY

# --- Patch verl: make the agent-loop system-prompt probe tolerant of strict
# chat templates. Gemma-2 forbids a system role and requires strict
# user/assistant alternation, which crashes initialize_system_prompt() during
# rollout. The wrapper falls back to an empty system prompt ONLY on error, so
# models whose template renders fine (Qwen/DS/Llama) are completely unaffected
# — they never hit the except branch. Idempotent (safe to re-run).
echo "==> patching verl chat_template.initialize_system_prompt (strict-template safe)"
python - <<'PY'
import pathlib
p = pathlib.Path("verl/verl/utils/chat_template.py")
if not p.exists():
    print("    WARNING: verl/verl/utils/chat_template.py not found; skipping")
else:
    s = p.read_text()
    if "_orig_initialize_system_prompt" in s:
        print("    already patched")
    elif "def initialize_system_prompt(" not in s:
        print("    symbol initialize_system_prompt not found; skipping")
    else:
        s = s.replace("def initialize_system_prompt(",
                      "def _orig_initialize_system_prompt(", 1)
        s += (
            "\n\ndef initialize_system_prompt(*args, **kwargs):\n"
            "    try:\n"
            "        return _orig_initialize_system_prompt(*args, **kwargs)\n"
            "    except Exception as e:\n"
            "        import warnings\n"
            "        warnings.warn(f'initialize_system_prompt fell back to empty ({e}); '\n"
            "                      'expected for Gemma-style templates with no system role.')\n"
            "        return ''\n"
        )
        p.write_text(s)
        print("    patched")
PY

if [ -n "${HF_TOKEN:-}" ]; then hf auth login --token "${HF_TOKEN}" || true; fi
if [ -n "${WANDB_API_KEY:-}" ]; then wandb login --relogin "${WANDB_API_KEY}" || true; fi

# Pre-warm HF cache and resolve to a local snapshot path so Ray workers
# never hit the HF API again. Using a local path makes transformers skip
# the is_base_mistral() model_info() call, which always requires a live
# network request and would fail with HF_HUB_OFFLINE=1 or hit 429 limits.
echo "==> pre-warming HF cache for ${MODEL_PATH}"
MODEL_PATH="$(python - <<PY
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoConfig
import os
local = snapshot_download("${MODEL_PATH}")
AutoConfig.from_pretrained(local)
AutoTokenizer.from_pretrained(local)
print(local)
PY
)"
echo "==> resolved model path: ${MODEL_PATH}"

# LP/L1 reward files (single_lp.py, quiz_lp.py, single_l1_exact.py,
# single_l1_max.py) each load their own tokenizer for token-length counting.
# They must use this SAME resolved local path, not the bare HF repo id —
# AutoTokenizer.from_pretrained(repo_id) internally resolves "main" -> commit
# hash via a network HEAD request even when fully cached, which HF_HUB_OFFLINE
# below blocks (LocalEntryNotFoundError), exactly the failure mode the local-
# path resolution above exists to avoid for the main model load. Confirmed by
# reproducing: bare repo id fails offline post-prewarm, local path succeeds.
export L1_TOKENIZER="${MODEL_PATH}"
# single_lp.py had no override at all (hardcoded bare repo id) — hit the
# exact same offline-mode failure 100% of the time (7/7 reward workers,
# qwen-grpo-single-lp03-s42, 2026-07-20), collapsing response_length/mean
# 300->37 tokens by step ~140 before the run was killed. Fixed in the
# reward file to read this var; wire it here the same way as L1_TOKENIZER.
export LP_TOKENIZER="${MODEL_PATH}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# --- Pull pre-staged parquets -------------------------------------------------
# L1 modes pull from a SEPARATE staged dataset directory (e.g. gsm8k_l1)
# that prepare_data.sh built with --l1-augment. Otherwise use the plain one.
if [ "${L1_MODE}" != "off" ]; then
    EFFECTIVE_DATASET="${DATASET}_l1"
    echo "==> L1_MODE=${L1_MODE}: routing to L1-augmented dataset '${EFFECTIVE_DATASET}'"
else
    EFFECTIVE_DATASET="${DATASET}"
fi
DATA_DIR="data/${VARIANT}"
mkdir -p "${DATA_DIR}"
STAGING_DATA="/staging/${CHTC_USER}/datasets/${EFFECTIVE_DATASET}/${VARIANT}"
for split in train test; do
    SRC="${STAGING_DATA}/${split}.parquet"
    if [ ! -f "${SRC}" ]; then
        echo "ERROR: missing ${SRC}"
        if [ "${L1_MODE}" != "off" ]; then
            echo "       For L1: build with"
            echo "         DATASET=${DATASET}_l1 ./submit_prepare_data.sh"
            echo "       (prepare_data.sh strips the _l1 suffix and adds --l1-augment.)"
        else
            echo "       Build/upload all 4 parquets to /staging before submit (see chtc/README.md)."
        fi
        exit 1
    fi
    cp "${SRC}" "${DATA_DIR}/${split}.parquet"
done
echo "==> dataset: ${DATA_DIR}/{train,test}.parquet"

# Placeholder so HTCondor's transfer never holds the job.
tar -czf "${INITIAL_PWD}/checkpoint.tar.gz" --files-from /dev/null

# --- Variant + dataset-specific budgets ---------------------------------------
# Response budget T differs by dataset because answer length differs:
#   gsm8k / svamp        — short numeric answers, short CoTs   → T=512
#   math12k / math500    — LaTeX competition problems          → T=1024
# Prompt budget for QUIZ also differs: 5 MATH problems concatenated need
# more headroom than 5 GSM8K problems.
# Hard cap from Qwen2.5-Math-1.5B-Instruct: prompt + response ≤ 4096.
if [ "${VARIANT}" = "single" ]; then
    # math12k / math500 LaTeX problems can tokenize to >1024 tokens
    # (we saw 1388 in practice on math12k); bump PROMPT_LEN to absorb the
    # long tail. Combined with data.truncation=left below, no row crashes.
    case "${DATASET}" in
        math12k|math500) PROMPT_LEN=2048; RESP_LEN=1024 ;;
        *)               PROMPT_LEN=1024; RESP_LEN=512  ;;
    esac
    BATCH=32
    case "${L1_MODE}" in
        off)
            REWARD_FILE="src/dynamic_reasoning/rewards/single.py"
            if awk -v a="${LP_ALPHA}" 'BEGIN { exit !(a+0 > 0) }'; then
                REWARD_FILE="src/dynamic_reasoning/rewards/single_lp.py"
                echo "==> length-penalty enabled: alpha=${LP_ALPHA}, T=${RESP_LEN}"
                export LP_T="${RESP_LEN}"
            fi
            ;;
        exact|max)
            # L1 alpha is SCALE-COUPLED to the token budget. The L1 paper
            # (arxiv 2503.04697) uses alpha=0.0003 with n_gold ~ U[100, 4000],
            # i.e. calibrated to a 4000-token budget, so its max length penalty
            # alpha*|n_gold-n_y| ~ 0.0003*4000 = 1.2 is commensurate with the
            # 0/1 correctness term. Our RESP_LEN is smaller (512 gsm8k/svamp,
            # 1024 math*), so a literal 0.0003 makes the penalty only
            # 0.0003*RESP_LEN (~0.15 at T=512) — ~8x too weak. Rescale by
            # 4000/RESP_LEN to preserve the paper's penalty-to-correctness
            # ratio. Assumes L1_N_MAX==RESP_LEN at dataset-build time.
            # An explicit L1_ALPHA in the environment overrides the auto scale.
            L1_REF_ALPHA=0.0003; L1_REF_TMAX=4000
            if [ -z "${L1_ALPHA:-}" ]; then
                L1_ALPHA="$(awk -v a="${L1_REF_ALPHA}" -v tmax="${L1_REF_TMAX}" -v t="${RESP_LEN}" \
                    'BEGIN { printf "%.6g", a * tmax / t }')"
                echo "==> L1_ALPHA auto-scaled to RESP_LEN=${RESP_LEN}: ${L1_ALPHA}  (paper ${L1_REF_ALPHA} @ ${L1_REF_TMAX})"
            else
                echo "==> L1_ALPHA from env (override): ${L1_ALPHA}"
            fi
            export L1_ALPHA
            export L1_DELTA="${L1_DELTA:-0.5}"   # scale-free baseline bonus; kept at paper value
            if [ "${L1_MODE}" = "exact" ]; then
                REWARD_FILE="src/dynamic_reasoning/rewards/single_l1_exact.py"
                echo "==> L1-Exact reward (Eq 1)  alpha=${L1_ALPHA}"
            else
                REWARD_FILE="src/dynamic_reasoning/rewards/single_l1_max.py"
                echo "==> L1-Max reward (Eq 2)  alpha=${L1_ALPHA}  delta=${L1_DELTA}"
            fi
            ;;
    esac
else
    # Quiz = 5 problems concatenated. math12k saw a 2069-token quiz in
    # practice; bump prompt budget to 3000 to absorb the long tail.
    # Sum stays ≤ 4096 (model max_position_embeddings): 3000 + 1024 = 4024.
    case "${DATASET}" in
        math12k|math500) PROMPT_LEN=3000; RESP_LEN=1024 ;;
        *)               PROMPT_LEN=1536; RESP_LEN=512  ;;
    esac
    BATCH=16
    REWARD_FILE="src/dynamic_reasoning/rewards/quiz.py"
    if awk -v a="${LP_ALPHA}" 'BEGIN { exit !(a+0 > 0) }'; then
        REWARD_FILE="src/dynamic_reasoning/rewards/quiz_lp.py"
        echo "==> length-penalty enabled on quiz: alpha=${LP_ALPHA}, T=${RESP_LEN}"
        export LP_T="${RESP_LEN}"
    fi
fi
echo "==> budgets: PROMPT_LEN=${PROMPT_LEN}  RESP_LEN=${RESP_LEN}  BATCH=${BATCH}"

# --- GPU parallelism / memory tier ---------------------------------------------
# BATCH (and everything derived from it, like ppo_mini_batch_size below) is a
# LOCKED knob — it must stay identical to every prior run for reproducibility.
# ppo_mini_batch_size itself is passed UNCHANGED (still BATCH/2, same as every
# prior single-GPU run) — verl normalizes it internally for us:
#   actor.ppo_mini_batch_size *= rollout.n         (fsdp_workers.py:242)
#   actor.ppo_mini_batch_size //= device_mesh.size() == N_GPUS   (fsdp_workers.py:243)
# i.e. the real per-GPU mini-batch verl trains on is (BATCH/2 * ROLLOUT_N) / N_GPUS.
# ROLLOUT_N must match the actor_rollout_ref.rollout.n flag in the launch command
# below (both reference this one variable so they can't drift out of sync).
ROLLOUT_N=8
MINI_BATCH=$((BATCH / 2))
NORMALIZED_MINI_BATCH=$(( MINI_BATCH * ROLLOUT_N ))
if [ $(( NORMALIZED_MINI_BATCH % N_GPUS )) -ne 0 ]; then
    echo "ERROR: verl's normalized ppo_mini_batch_size=${MINI_BATCH}*${ROLLOUT_N}=${NORMALIZED_MINI_BATCH}"
    echo "       is not divisible by n_gpus=${N_GPUS}. Pick a divisor of ${NORMALIZED_MINI_BATCH} for n_gpus."
    exit 1
fi
MINI_BATCH_PER_GPU=$(( NORMALIZED_MINI_BATCH / N_GPUS ))

# Offload / micro-batch / vLLM KV-cache settings are pure systems knobs — they
# change speed and memory footprint, never the math. Verified against verl
# v0.7.0 source (dp_actor.py update_policy): each micro-batch's loss is
# rescaled by response_mask.shape[0]/ppo_mini_batch_size before backward(), so
# summing gradients over micro-batches is the exact mathematical equivalent of
# one full-mini-batch forward/backward — not an approximation. GRPO's
# group-relative advantage normalization (core_algos.py compute_grpo_outcome_advantage)
# runs once on the full gathered rollout batch, upstream of the mini/micro split,
# so it's untouched by any of this either. verl itself hard-asserts divisibility
# (fsdp_workers.py:256) rather than silently mis-training, so there's no silent-
# wrong-result failure mode — only a crash if misconfigured, which the shrink-to-
# divisor logic below avoids. 40GB tier reproduces the exact settings every
# historical single-GPU run used; 80GB tier relaxes offload and widens
# micro-batches now that there's headroom, cut down to whatever divides the
# (locked, verl-normalized) per-GPU mini-batch evenly.
if [ "${GPU_MEM_MB}" -ge 80000 ]; then
    FSDP_PARAM_OFFLOAD=false
    FSDP_OPTIM_OFFLOAD=false
    _tier_micro_bsz=4
    case "${DATASET}" in
        # Longer budgets (2048-3000 prompt + 1024 resp) grow update-phase
        # buffers under GRPO's n=8 rollout more than gsm8k's ~1.5k-token
        # sequences; trade vLLM pool for training-side margin, same logic
        # proven on the PPO tier (train_ppo.sh 2026-07-19/20).
        math12k|math500) ROLLOUT_GPU_UTIL=0.5 ;;
        # 0.5, not 0.6, until a live run confirms headroom (PPO's tier only
        # got its higher values after gsm8k OOM'd at the first guess) — see
        # perf/max_memory_reserved_gb in wandb before raising this.
        # *)                ROLLOUT_GPU_UTIL=0.5 ;;
    esac
else
    FSDP_PARAM_OFFLOAD=true
    FSDP_OPTIM_OFFLOAD=true
    _tier_micro_bsz=1
    ROLLOUT_GPU_UTIL=0.5
fi
PPO_MICRO_BSZ="${_tier_micro_bsz}"
while [ "${PPO_MICRO_BSZ}" -gt 1 ] && [ $(( MINI_BATCH_PER_GPU % PPO_MICRO_BSZ )) -ne 0 ]; do
    PPO_MICRO_BSZ=$((PPO_MICRO_BSZ / 2))
done
LOGPROB_MICRO_BSZ="${PPO_MICRO_BSZ}"
echo "==> GPU tier: N_GPUS=${N_GPUS} GPU_MEM_MB=${GPU_MEM_MB}  mini_batch_per_gpu=${MINI_BATCH_PER_GPU}"
echo "    fsdp_offload(param/optim)=${FSDP_PARAM_OFFLOAD}/${FSDP_OPTIM_OFFLOAD}  micro_bsz(ppo/logprob)=${PPO_MICRO_BSZ}/${LOGPROB_MICRO_BSZ}  rollout.gpu_memory_utilization=${ROLLOUT_GPU_UTIL}"

# --- L1 config sanity banner (all 4 knobs in one place) -----------------------
# n_min/n_max come from the parquet (build-time truth); alpha/delta/T from the
# reward-selection block above. Cross-checks that the dataset you're training on
# actually carries n_gold and that the range matches the scaled alpha's budget.
if [ "${VARIANT}" = "single" ] && [ "${L1_MODE}" != "off" ]; then
    echo "==> L1 CONFIG CHECK --------------------------------------------"
    set +e
    python - "${DATA_DIR}/train.parquet" "${RESP_LEN}" <<'PY'
import sys, pandas as pd
df = pd.read_parquet(sys.argv[1])
resp_len = int(sys.argv[2])
ng = df["extra_info"].apply(lambda e: (e or {}).get("n_gold")).dropna()
if not len(ng):
    print("    *** WARNING: no n_gold in parquet -> L1 reward degrades to plain "
          "correctness. Rebuild with DATASET=<name>_l1 ./submit_prepare_data.sh ***")
    cit(0)
n_max = int(ng.max())
print(f"    n_gold (parquet): n_min={int(ng.min())}  n_max={n_max}  "
      f"mean={ng.mean():.1f}  rows={len(ng)}/{len(df)}")
# L1_ALPHA is auto-scaled assuming L1_N_MAX == RESP_LEN (reward-selection
# block above). A mismatch silently miscalibrates the penalty-to-correctness
# ratio -- exactly what happened when math12k_l1 was built with n_max=512
# while training scaled alpha for 1024 (~2x-weak penalty). Small tolerance:
# randint rarely lands exactly on n_max in finite samples.
if abs(n_max - resp_len) > max(16, resp_len // 20):
    print(f"    *** MISMATCH: parquet n_gold max={n_max} but RESP_LEN={resp_len}. "
          f"L1_ALPHA was scaled for RESP_LEN, so the effective penalty ratio is "
          f"off by ~{resp_len / n_max:.1f}x. Rebuild the _l1 dataset "
          f"(prepare_data.sh now auto-picks the per-dataset n_max) or export "
          f"L1_ALPHA explicitly. ***")
    sys.exit(3)
PY
    L1_CHECK_EXIT=$?
    set -e
    if [ "${L1_CHECK_EXIT}" -eq 3 ] && [ "${L1_ALLOW_NMAX_MISMATCH:-0}" != "1" ]; then
        echo "ERROR: L1 n_gold/RESP_LEN mismatch (see above). Aborting before training."
        echo "       Set L1_ALLOW_NMAX_MISMATCH=1 to proceed anyway."
        exit 1
    elif [ "${L1_CHECK_EXIT}" -ne 0 ] && [ "${L1_CHECK_EXIT}" -ne 3 ]; then
        echo "    (could not read n_gold from parquet)"
    fi
    echo "    reward params:    L1_ALPHA=${L1_ALPHA}  L1_DELTA=${L1_DELTA}  T(RESP_LEN)=${RESP_LEN}"
    echo "---------------------------------------------------------------"
fi

# IMPORTANT: must be an absolute path. verl runs main_ppo via Hydra,
# which changes CWD before the reward fn loads — relative paths silently
# fall back to verl's default scorer (which returns 0 for boxed answers).
REWARD_PATH_ABS="$(pwd)/${REWARD_FILE}"
[ -f "${REWARD_PATH_ABS}" ] || { echo "ERROR: reward file not at ${REWARD_PATH_ABS}"; exit 1; }
echo "==> reward fn: ${REWARD_PATH_ABS}"

# Pre-flight: exercise both reward functions on synthetic-but-realistic
# inputs. Catches "math_verify import broken", "regex bug", "signature
# changed" before we burn 6 hours discovering reward=0 in wandb.
echo "==> pre-flight: scripts/test_rewards.py"
if ! python scripts/test_rewards.py; then
    echo "ERROR: reward sanity test failed. Aborting before launching verl."
    exit 1
fi

CKPT_DIR="results/grpo_${VARIANT}_${RUN_NAME}"

# --- Launch verl GRPO ---------------------------------------------------------
# Same shape as Optional/train_ppo_gsm8k.sh, with:
#   - algorithm.adv_estimator=grpo            (group-relative advantage)
#   - actor_rollout_ref.rollout.n=8           (8 completions/prompt for the group)
#   - use_kl_loss=true / kl_loss_coef=0.04    (DeepSeek-R1 style: KL in loss, not reward)
#   - no critic                                (GRPO doesn't use a value head)
#   - custom_reward_function points to our rewards/${VARIANT}.py
#   - FSDP CPU offload / micro-batch / vLLM KV-cache sized per GPU_MEM_MB tier,
#     spread across N_GPUS data-parallel workers (see GPU parallelism block above)
echo "==> launching verl GRPO (${VARIANT})"
set +e
python -m verl.trainer.main_ppo \
    data.train_files="${DATA_DIR}/train.parquet" \
    data.val_files="${DATA_DIR}/test.parquet" \
    data.prompt_key=prompt \
    data.max_prompt_length=${PROMPT_LEN} \
    data.max_response_length=${RESP_LEN} \
    data.train_batch_size=${BATCH} \
    data.truncation=left \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.actor.kl_loss_coef=0.04 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BATCH} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BSZ} \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.data_loader_seed=${SEED} \
    actor_rollout_ref.actor.fsdp_config.param_offload=${FSDP_PARAM_OFFLOAD} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${FSDP_OPTIM_OFFLOAD} \
    actor_rollout_ref.actor.fsdp_config.seed=${SEED} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.prompt_length=${PROMPT_LEN} \
    actor_rollout_ref.rollout.response_length=${RESP_LEN} \
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_UTIL} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.dtype=bfloat16 \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${LOGPROB_MICRO_BSZ} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=${FSDP_PARAM_OFFLOAD} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${LOGPROB_MICRO_BSZ} \
    algorithm.adv_estimator=grpo \
    algorithm.kl_ctrl.kl_coef=0.001 \
    custom_reward_function.path="${REWARD_PATH_ABS}" \
    custom_reward_function.name=compute_score \
    hydra.job.chdir=False \
    trainer.logger=['console','wandb'] \
    trainer.val_before_train=True \
    trainer.test_freq=500 \
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.nnodes=1 \
    trainer.save_freq=500 \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.total_training_steps=500 \
    trainer.total_epochs=25 \
    trainer.project_name=dynamic-reasoning-v3-grpo-math \
    trainer.experiment_name="grpo-${VARIANT}-${RUN_NAME}" \
    trainer.default_local_dir="${CKPT_DIR}"
TRAIN_EXIT=$?
set -e

if [ "${TRAIN_EXIT}" -ne 0 ]; then
    echo "ERROR: verl exited ${TRAIN_EXIT}. Placeholder tarball will be transferred."
fi

# --- Tar checkpoint to /staging (never via /home; quota is 40 GB).
if [ -d "${CKPT_DIR}" ]; then
    # --- Defensive shell-level pruning ---
    # verl's max_actor_ckpt_to_keep / max_critic_ckpt_to_keep flags are
    # unreliable across versions: some versions only prune actor/critic
    # subdirs but leave data.pt (dataloader state) behind, others silently
    # no-op. We do an explicit cleanup before tarring: keep only the LAST
    # KEEP_LAST step dirs by step number; rm -rf everything else. This
    # caps tarball size regardless of what verl did internally.
    # KEEP_LAST=1: final checkpoint only — eval does not need prior steps.
    KEEP_LAST=1
    echo "==> pruning ${CKPT_DIR}: keeping the ${KEEP_LAST} most recent global_step_* dirs"
    pushd "${CKPT_DIR}" > /dev/null
    BEFORE_BYTES=$(du -sb . 2>/dev/null | cut -f1 || echo 0)
    ls -1d global_step_* 2>/dev/null | sort -V | head -n -${KEEP_LAST} | while read dir; do
        size=$(du -sh "${dir}" 2>/dev/null | cut -f1)
        echo "  rm -rf ${dir}  (${size})"
        rm -rf "${dir}"
    done
    AFTER_BYTES=$(du -sb . 2>/dev/null | cut -f1 || echo 0)
    echo "  freed: $(( (BEFORE_BYTES - AFTER_BYTES) / 1024 / 1024 )) MB"
    popd > /dev/null

    # Drop optimizer state and dataloader state before tarring.
    # eval.sh only needs model_world_size_*.pt (FSDP weights) for the merger —
    # optimizer state (m/v tensors in fp32) and dataloader state are not used.
    # This cuts GRPO tarballs from ~34 GB to ~4 GB, PPO from ~62 GB to ~6 GB.
    echo "==> stripping optimizer + dataloader state files"
    find "${CKPT_DIR}" -name "optim_world_size_*.pt" -delete
    find "${CKPT_DIR}" -name "data.pt" -delete
    echo "==> checkpoint after strip: $(du -sh "${CKPT_DIR}" 2>/dev/null | cut -f1)"

    STAGING_CKPT_DIR="/staging/${CHTC_USER}/checkpoints"
    mkdir -p "${STAGING_CKPT_DIR}"
    _script="${BASH_SOURCE[0]}"
    [[ "${_script}" != */* ]] && _script="${PWD}/${_script}"
    _here="$(cd "$(dirname "${_script}")" && pwd)"
    # shellcheck disable=SC1091
    source "${_here}/chtc_ckpt_tar_name.sh"
    _tb="$(chtc_ckpt_tar_basename grpo "${VARIANT}" "${RUN_NAME}" "${DATASET}" "${ORIG_MODEL_PATH}" "${LP_ALPHA}" "${SEED}" "${L1_MODE}")"
    STAGING_CKPT="${STAGING_CKPT_DIR}/${_tb}"
    echo "==> tarring ${CKPT_DIR} -> ${STAGING_CKPT}"
    if tar -czf "${STAGING_CKPT}" -C "$(dirname "${CKPT_DIR}")" "$(basename "${CKPT_DIR}")"; then
        ls -lh "${STAGING_CKPT}"
        echo "==> deleting local ${CKPT_DIR} (now on /staging)"
        rm -rf "${CKPT_DIR}"
    else
        echo "ERROR: tar to /staging FAILED — keeping ${CKPT_DIR} for inspection"
    fi
else
    echo "WARNING: ${CKPT_DIR} not found — only placeholder tarball exists."
fi

exit "${TRAIN_EXIT}"
