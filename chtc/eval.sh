#!/bin/bash
# Execute-node eval script — runs verl rollout + scoring on a checkpoint
# (or the base model) for either the 1319-question single test set or the
# 263-quiz matched test set, replicating
#   codebase/Single-Question Pipeline/run_gsm8k.sh
#   codebase/Quiz Format Pipeline/run_matched_quiz_rollout_fixed.sh
# exactly — same prompts, same decoding, same scorer.
#
# Args:
#   $1  variant       single | quiz
#   $2  model_path    HF id (e.g. Qwen/Qwen2.5-Math-1.5B-Instruct) OR an
#                     absolute path to a verl checkpoint dir (or staging
#                     tarball name like "grpo-single-myrun.tar.gz")

set -euo pipefail

# shellcheck disable=SC1091
source .env

VARIANT="${1:?usage: $0 <single|quiz> <model_or_checkpoint> [dataset] [resp_len] [n_gold_budget]}"
MODEL_ARG="${2:?usage: $0 <single|quiz> <model_or_checkpoint> [dataset] [resp_len] [n_gold_budget]}"
DATASET="${3:-${DATASET:-gsm8k}}"
# Optional override for the response-length cap. Empty => use defaults below.
# Used by the multi-budget eval sweep (single@1024 / quiz@1024 / quiz@2048).
RESP_LEN_OVERRIDE="${4:-${EVAL_RESP_LEN:-}}"
# Optional L1 fixed-budget selector: loads test_T<N>.parquet (every prompt
# says "Think for N tokens." with the SAME N) instead of test.parquet.
# One eval per N gives one point on the L1 accuracy-vs-budget curve
# (arxiv 2503.04697 Fig. 2). Only meaningful for _l1 datasets + single fmt.
# "-" is an explicit "unset" sentinel: condor's `arguments` line drops empty
# $(vars), which would shift later positional args, so submit_eval.sh passes
# "-" instead of "".
N_GOLD_BUDGET="${5:-${EVAL_N_GOLD_BUDGET:-}}"
[ "${RESP_LEN_OVERRIDE}" = "-" ] && RESP_LEN_OVERRIDE=""
[ "${N_GOLD_BUDGET}" = "-" ] && N_GOLD_BUDGET=""
if [ -n "${N_GOLD_BUDGET}" ] && [ "${VARIANT}" != "single" ]; then
    echo "ERROR: n_gold budget (test_T<N>.parquet) only exists for the single format (L1 is single-only)"
    exit 1
fi
echo "VARIANT: ${VARIANT}    MODEL_ARG: ${MODEL_ARG}    DATASET: ${DATASET}    RESP_LEN_OVERRIDE: ${RESP_LEN_OVERRIDE:-<unset>}    N_GOLD_BUDGET: ${N_GOLD_BUDGET:-<unset>}"

export USER="${CHTC_USER:-runner}"
export LOGNAME="${USER}"
INITIAL_PWD=$(pwd)
export HOME=$_CONDOR_SCRATCH_DIR
export HF_HOME=$_CONDOR_SCRATCH_DIR/hf_home
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCHINDUCTOR_CACHE_DIR=$_CONDOR_SCRATCH_DIR/torch_cache
export XDG_CACHE_HOME=$_CONDOR_SCRATCH_DIR/xdg_cache
# Ray plasma_store uses AF_UNIX sockets which cap path length at 107 bytes.
# _CONDOR_SCRATCH_DIR alone is ~70 chars, so Ray's nested session/sockets/
# path overflows. Pin Ray to /tmp/ray_$USER (short path) — same trick the
# train scripts use.
export RAY_TMPDIR=/tmp/ray_$USER

if [[ "${CUDA_VISIBLE_DEVICES:-}" =~ ^(GPU-|MIG-) ]]; then
    export CUDA_VISIBLE_DEVICES=0
fi
export VLLM_USAGE_DISABLE=1
export OUTLINES_CACHE_DIR=/tmp/.outlines

REPO=Dynamic_Reasoning
echo "==> fetching code from /staging/${CHTC_USER}/${REPO}.tar.gz"
cp "/staging/${CHTC_USER}/${REPO}.tar.gz" .
tar -xzf "${REPO}.tar.gz"; rm "${REPO}.tar.gz"
cd "${REPO}"

pip install -e ".[gpu]" --quiet
if [ ! -d "verl" ]; then
    git clone https://github.com/volcengine/verl.git -b v0.7.0
fi
pip install -e verl --quiet
pip install "math-verify>=0.5" --quiet

if [ -n "${HF_TOKEN:-}" ]; then
    hf auth login --token "${HF_TOKEN}" || true
fi

# --- Resolve MODEL_ARG ---
# If it ends in ".tar.gz" treat it as a /staging checkpoint tarball;
# otherwise hand it to verl as-is (HF id or absolute path).
#
# IMPORTANT: verl saves training checkpoints as FSDP-sharded weights
# WITHOUT a HF-compatible config.json. transformers.AutoTokenizer
# rejects them ("Unrecognized model … should have a `model_type` key").
# We have to run verl's model_merger to produce a real HF directory
# before vLLM can load the checkpoint for rollout.
if [[ "${MODEL_ARG}" == *.tar.gz ]]; then
    STAGING_CKPT="/staging/${CHTC_USER}/checkpoints/${MODEL_ARG}"
    [ -f "${STAGING_CKPT}" ] || { echo "ERROR: ${STAGING_CKPT} not found"; exit 1; }
    CKPT_DIR="$_CONDOR_SCRATCH_DIR/checkpoint"
    mkdir -p "${CKPT_DIR}"
    echo "==> extracting ${STAGING_CKPT} -> ${CKPT_DIR}"
    tar -xzf "${STAGING_CKPT}" -C "${CKPT_DIR}"

    ACTOR_DIR=$(find "${CKPT_DIR}" -type d -name "actor" | sort -V | tail -1)
    if [ -z "${ACTOR_DIR}" ]; then
        # legacy fallback — some saves put weights two levels deep
        ACTOR_DIR=$(find "${CKPT_DIR}" -mindepth 2 -maxdepth 2 -type d | sort -V | tail -1)
    fi
    [ -n "${ACTOR_DIR}" ] || { echo "ERROR: no actor/ dir under ${CKPT_DIR}"; exit 1; }
    echo "==> verl checkpoint: ${ACTOR_DIR}"

    # --- Merge FSDP shards -> HF format ---
    MERGED_DIR="${_CONDOR_SCRATCH_DIR}/merged_actor"
    rm -rf "${MERGED_DIR}"; mkdir -p "${MERGED_DIR}"

    # ---- Locate verl's model merger ----
    # Different verl forks/versions put it in different places. We do a
    # broad find so we don't have to hardcode every layout.
    echo "==> searching for verl model merger script"
    MERGER_CANDIDATES=$(
        find verl -type f \( -name "model_merger*.py" -o -name "*model_merger*.py" \
                            -o -name "checkpoint_merger*.py" -o -name "fsdp_*merger*.py" \) \
                 -not -path '*/test*' 2>/dev/null
    )
    echo "${MERGER_CANDIDATES}"
    MERGER_SCRIPT=$(echo "${MERGER_CANDIDATES}" | head -1)

    # Also try python -m forms.
    MERGER_M_FORMS=(
        "verl.scripts.model_merger"
        "verl.tools.model_merger"
        "verl.utils.checkpoint.model_merger"
        "verl.model_merger"
    )

    # Helper: try a single merger invocation; succeed if config.json appears.
    try_merge() {
        local cmd="$1"
        echo "==> trying: ${cmd}"
        rm -rf "${MERGED_DIR}"; mkdir -p "${MERGED_DIR}"
        # shellcheck disable=SC2086
        eval ${cmd} 2>&1 | tee /tmp/_merger.log
        if [ -f "${MERGED_DIR}/config.json" ]; then
            echo "==> merge SUCCEEDED via: ${cmd}"
            return 0
        fi
        return 1
    }

    set +e
    MERGED_OK=0

    # Try the file-path candidate first, with both invocation forms.
    if [ -n "${MERGER_SCRIPT}" ]; then
        for sub in "merge" ""; do
            CMD="python \"${MERGER_SCRIPT}\" ${sub} --backend fsdp --local_dir \"${ACTOR_DIR}\" --target_dir \"${MERGED_DIR}\""
            try_merge "${CMD}" && { MERGED_OK=1; break; }
        done
    fi

    # Fall back to module-form invocations.
    if [ "${MERGED_OK}" -eq 0 ]; then
        for mod in "${MERGER_M_FORMS[@]}"; do
            python -c "import ${mod}" 2>/dev/null || continue
            for sub in "merge" ""; do
                CMD="python -m ${mod} ${sub} --backend fsdp --local_dir \"${ACTOR_DIR}\" --target_dir \"${MERGED_DIR}\""
                try_merge "${CMD}" && { MERGED_OK=1; break; }
            done
            [ "${MERGED_OK}" -eq 1 ] && break
        done
    fi
    set -e

    if [ "${MERGED_OK}" -ne 1 ]; then
        echo ""
        echo "ERROR: could not merge verl checkpoint to HF format."
        echo "       Last merger output: /tmp/_merger.log (tail follows)"
        tail -40 /tmp/_merger.log 2>/dev/null
        echo ""
        echo "  Candidates searched:"
        echo "${MERGER_CANDIDATES}" | sed 's/^/    /'
        echo "  Module forms tried: ${MERGER_M_FORMS[*]}"
        echo ""
        echo "  Sanity dump (so we can fix this):"
        echo "  --- top-level of cloned verl repo ---"
        ls verl 2>/dev/null | head -30
        echo "  --- verl/scripts/ ---"
        ls verl/scripts 2>/dev/null | head -30
        echo "  --- any merger files anywhere in verl ---"
        find verl -type f -name "*merge*" 2>/dev/null | head -20
        exit 1
    fi

    MODEL_PATH="${MERGED_DIR}"
    echo "==> merged HF checkpoint at: ${MODEL_PATH}"
    ls -la "${MODEL_PATH}" | head -20
else
    MODEL_PATH="${MODEL_ARG}"
fi

# --- Pull pre-staged test parquet for the requested dataset ---
DATA_DIR="data/${DATASET}/${VARIANT}"
mkdir -p "${DATA_DIR}"
if [ -n "${N_GOLD_BUDGET}" ]; then
    TEST_BASENAME="test_T${N_GOLD_BUDGET}.parquet"
else
    TEST_BASENAME="test.parquet"
fi
TEST_SRC="/staging/${CHTC_USER}/datasets/${DATASET}/${VARIANT}/${TEST_BASENAME}"
if [ ! -f "${TEST_SRC}" ]; then
    echo "ERROR: missing ${TEST_SRC}"
    echo "       Build/upload the test parquet to /staging first:"
    echo "         DATASET=${DATASET} ./submit_prepare_data.sh"
    if [ -n "${N_GOLD_BUDGET}" ]; then
        echo "       (fixed-budget test_T<N>.parquet files are built by"
        echo "        build_dataset.py --l1-augment; re-run prepare_data for"
        echo "        the _l1 dataset if only test.parquet is staged)"
    fi
    exit 1
fi
TEST_REL="${DATA_DIR}/${TEST_BASENAME}"
cp "${TEST_SRC}" "${TEST_REL}"

# --- Rollout settings ---
# Qwen2.5-Math-1.5B-Instruct max_position_embeddings = 4096, so
# PROMPT_LEN + RESP_LEN must stay <= 4096.
#
# Single Q/A: short prompt (~100-300 tokens), generous response budget.
# Quiz: 5 questions concatenated. Length depends on the dataset:
#   - GSM8K / SVAMP: word problems, ~50-100 tokens each → 5 fit in 768
#   - math12k / MATH-500: LaTeX competition problems, ~200-400 tokens each
#     → 5 concatenated need ~2000 tokens of prompt budget. The original
#     768/3072 setting hard-failed with a 400 (max_tokens > max_model_len)
#     because actual prompt + RESP_LEN exceeded 4096.
if [ "${VARIANT}" = "single" ]; then
    PROMPT_LEN=1024; RESP_LEN=2048
else
    case "${DATASET}" in
        gsm8k|svamp)
            # short word problems — original baseline settings (apples-to-apples
            # with the existing GSM8K-quiz baseline of 63.8% accuracy).
            PROMPT_LEN=768;  RESP_LEN=3072
            ;;
        math12k|math500)
            # MATH-style LaTeX problems — bump prompt budget; total = 4096.
            PROMPT_LEN=2048; RESP_LEN=2048
            ;;
        *)
            PROMPT_LEN=2048; RESP_LEN=2048
            ;;
    esac
fi
# Optional override (4th arg / EVAL_RESP_LEN env). Used by the multi-budget
# eval sweep to test the same checkpoint at different response caps. If the
# override would push PROMPT_LEN + RESP_LEN past the Qwen 4096-tok cap, shrink
# PROMPT_LEN to fit (data.truncation=left handles long prompts gracefully).
if [ -n "${RESP_LEN_OVERRIDE}" ]; then
    echo "==> RESP_LEN override: ${RESP_LEN} -> ${RESP_LEN_OVERRIDE}"
    RESP_LEN="${RESP_LEN_OVERRIDE}"
    MAX_CTX=4096
    if [ $((PROMPT_LEN + RESP_LEN)) -gt ${MAX_CTX} ]; then
        NEW_PROMPT=$((MAX_CTX - RESP_LEN))
        echo "==> PROMPT_LEN ${PROMPT_LEN} + RESP_LEN ${RESP_LEN} > ${MAX_CTX}; shrinking PROMPT_LEN to ${NEW_PROMPT}"
        PROMPT_LEN=${NEW_PROMPT}
    fi
fi
echo "==> rollout budget: PROMPT_LEN=${PROMPT_LEN}  RESP_LEN=${RESP_LEN}  (DATASET=${DATASET})"

OUT_PARQUET="${INITIAL_PWD}/rollout_${VARIANT}.parquet"

echo "================================================================"
echo "  Rollout dispatch sanity check"
echo "================================================================"
echo "  MODEL_PATH         : ${MODEL_PATH}"
if [ -d "${MODEL_PATH}" ]; then
    echo "  config.json present: $([ -f ${MODEL_PATH}/config.json ] && echo YES || echo NO)"
    echo "  files:"
    ls -la "${MODEL_PATH}" | head -20
fi
echo "  TEST_REL           : ${TEST_REL}  ($(wc -l < ${TEST_REL} 2>/dev/null || echo '?') rows)"
echo "  OUT_PARQUET        : ${OUT_PARQUET}"
echo "================================================================"

echo "==> rolling out (${VARIANT}) on ${MODEL_PATH}"
python -m verl.trainer.main_generation_server \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=1 \
    data.train_files="${TEST_REL}" \
    +data.output_path="${OUT_PARQUET}" \
    data.prompt_key=prompt \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.temperature=0 \
    actor_rollout_ref.rollout.prompt_length=${PROMPT_LEN} \
    actor_rollout_ref.rollout.response_length=${RESP_LEN} \
    actor_rollout_ref.rollout.do_sample=False \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.65 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.dtype=float16 \
    actor_rollout_ref.rollout.max_num_seqs=64 \
    actor_rollout_ref.rollout.max_num_batched_tokens=12288 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.rollout.enforce_eager=True

# --- Score the rollout, reusing the existing evaluators verbatim. ---
RESULTS_JSON="${INITIAL_PWD}/eval_${VARIANT}.json"
if [ "${VARIANT}" = "single" ]; then
    bash "codebase/Single-Question Pipeline/evaluate_gsm8k_rollout.sh" \
        "${OUT_PARQUET}" "${RESULTS_JSON}"
else
    python "codebase/Quiz Format Pipeline/evaluate_quiz_rollout.py" \
        "${OUT_PARQUET}" "${RESULTS_JSON}"
fi

# --- Per-prompt metrics: response length distribution + accuracy ----
# Writes <basename>_metrics.json + <basename>_per_prompt.csv next to OUT_PARQUET.
# These are the inputs to scripts/compare_two_rollouts.py for paired analysis.
echo "==> computing per-prompt metrics (length distribution)"
python scripts/compute_eval_metrics.py \
    "${OUT_PARQUET}" \
    --variant "${VARIANT}" \
    --out-dir "${INITIAL_PWD}"

echo "==> done. Files transferring back:"
echo "    ${OUT_PARQUET}"
echo "    ${RESULTS_JSON}"
echo "    ${INITIAL_PWD}/$(basename "${OUT_PARQUET}" .parquet)_metrics.json"
echo "    ${INITIAL_PWD}/$(basename "${OUT_PARQUET}" .parquet)_per_prompt.csv"
