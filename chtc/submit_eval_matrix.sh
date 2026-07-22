#!/bin/bash
# Submit evals across the full checkpoint matrix + the base model(s).
#
# Generic over every axis we currently sweep — model family, algo, reward
# variant, training seed, training dataset, eval dataset, and eval format
# (single-Q/A vs quiz). Configure via env vars; defaults reproduce the
# original Qwen PPO 5-variant × 3-seed GSM8K single-format batch:
#
#   FAMILIES="..."          model family tag(s) used in training run names
#                           (also picks each family's base-model HF id)
#                           [qwen]                       (qwen | ds)
#   ALGOS="..."             training algorithm(s) in tarball names
#                           [ppo]                        (ppo | grpo)
#   TAGS="..."              reward-variant tags (see below)
#                           [single quiz single-lp single-l1exact single-l1max]
#   SEEDS="..."             training seeds                [42 123 456]
#   TRAIN_DATASET=...       dataset the checkpoints were trained on;
#                           selects which tarballs to look up      [gsm8k]
#   EVAL_DATASETS="..."     test set(s) to evaluate on (gsm8k|math12k|
#                           math500|svamp)                [gsm8k]
#   EVAL_FORMATS="..."      test format(s): single (1319/263-row single
#                           Q/A set) and/or quiz (5-question matched set)
#                           [single]
#   EVAL_BUDGETS="..."      L1 fixed thinking budgets (e.g. "64 128 256 512").
#                           When set, l1* tags are evaluated once per budget
#                           on test_T<N>.parquet (accuracy-vs-budget curve)
#                           instead of the random-N test.parquet     []
#   SKIP_BASE=1             don't submit base-model evals       [0]
#
# Any of FAMILIES / ALGOS / TAGS / SEEDS / EVAL_DATASETS / EVAL_FORMATS
# accepts a space-separated list — the script submits the full cross
# product. Add a new axis value (a seed, a dataset, "quiz") by passing it
# in, not by writing a new script.
#
# Tag → tarball-prefix mapping: a tag containing "quiz" maps to the
# <ALGO>-quiz training variant, everything else to <ALGO>-single. The
# training run name is assumed to follow submit_seed_batch.sh's pattern:
#   <FAMILY>-<ALGO>-<tag>-s<seed>
#
# Tarball basenames on /staging embed the RESOLVED model snapshot path
# (var_lib_condor_execute_slot..._hf_home_hub_models--Qwe...), which is
# job-specific and unpredictable. So we resolve each tarball by globbing
# /staging/$CHTC_USER/checkpoints/ with the deterministic prefix
# "<algo>-<variant>-<run_name>__<train_dataset>__" instead of hardcoding.
#
# Run from the CHTC head node:
#   cd ~/Dynamic_Reasoning/chtc
#   bash submit_eval_matrix.sh
#
# Examples:
#   DRY_RUN=1 bash submit_eval_matrix.sh                       # print, don't submit
#   EVAL_FORMATS="single quiz" bash submit_eval_matrix.sh       # add quiz eval to the existing gsm8k single-Q/A batch
#   EVAL_DATASETS="gsm8k math500 svamp" bash submit_eval_matrix.sh   # cross-dataset
#   FAMILIES="qwen ds" ALGOS="ppo grpo" TAGS="single quiz" bash submit_eval_matrix.sh
#   SEEDS="42 123 456 789 1024" EVAL_FORMATS=quiz bash submit_eval_matrix.sh   # full 5-seed quiz sweep
#
# RUN_NAME pattern (results/ + logs/ dirs):
#   eval-<FAMILY>-<ALGO>-<tag>-s<seed>-<EVAL_DATASET>-<EVAL_FORMAT>
#   eval-<FAMILY>-base-<EVAL_DATASET>-<EVAL_FORMAT>
#
# Idempotent: a run whose results/<run>/rollout_<fmt>_metrics.json already
# exists is skipped, so it is safe to re-run after partial failures or to
# layer a new EVAL_FORMATS/EVAL_DATASETS value onto an existing batch.

set -euo pipefail
cd "$(dirname "$0")"

# shellcheck disable=SC1091
source .env

DRY_RUN="${DRY_RUN:-0}"
FAMILIES="${FAMILIES:-qwen}"
ALGOS="${ALGOS:-ppo}"
TAGS="${TAGS:-single quiz single-lp single-l1exact single-l1max}"
SEEDS="${SEEDS:-42 123 456}"
TRAIN_DATASET="${TRAIN_DATASET:-gsm8k}"
EVAL_DATASETS="${EVAL_DATASETS:-gsm8k}"
EVAL_FORMATS="${EVAL_FORMATS:-single}"
SKIP_BASE="${SKIP_BASE:-0}"
# Optional fixed-budget sweep for L1 evals (space-separated n_gold values,
# e.g. "64 128 256 512"). When set, l1* tags (and base runs on _l1 datasets)
# are evaluated once per budget on test_T<N>.parquet instead of the random-N
# test.parquet — the L1 paper's accuracy-vs-budget protocol. Empty => single
# random-N run per l1 checkpoint (in-distribution average over budgets).
EVAL_BUDGETS="${EVAL_BUDGETS:-}"
RESP_LEN="${RESP_LEN:-}"
RESP_SUFFIX=""
[ -n "${RESP_LEN}" ] && RESP_SUFFIX="-r${RESP_LEN}"
CKPT_DIR="/staging/${CHTC_USER}/checkpoints"

base_model_for() {
    case "$1" in
        qwen) echo "Qwen/Qwen2.5-Math-1.5B-Instruct" ;;
        ds)   echo "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B" ;;
        *)    echo "ERROR: unknown FAMILY '$1' (expected qwen|ds)" >&2; return 1 ;;
    esac
}

# Resolve a tarball by its deterministic prefix. Fails loudly on 0 or >1 match.
resolve_tarball() {
    local prefix="$1"
    local matches
    matches=$(find "${CKPT_DIR}" -maxdepth 1 -name "${prefix}__${TRAIN_DATASET}__*.tar.gz" -printf '%f\n' 2>/dev/null || true)
    local n
    n=$(echo "${matches}" | grep -c . || true)
    if [ "${n}" -ne 1 ]; then
        echo "ERROR: expected exactly 1 tarball matching '${prefix}__${TRAIN_DATASET}__*.tar.gz' in ${CKPT_DIR}, got ${n}:" >&2
        echo "${matches}" | sed 's/^/    /' >&2
        return 1
    fi
    echo "${matches}"
}

submit_eval() {
    local run="$1" fmt="$2" model="$3" eval_ds="$4" budget="${5:-}"
    if [ -f "results/${run}/rollout_${fmt}_metrics.json" ]; then
        echo "[skip] ${run} (already done)"
        return
    fi
    local cmd="./submit_eval.sh ${run} ${fmt} ${model} ${eval_ds}"
    if [ -n "${budget}" ]; then
        cmd="${cmd} ${RESP_LEN:-''} ${budget}"
    elif [ -n "${RESP_LEN}" ]; then
        cmd="${cmd} ${RESP_LEN}"
    fi
    if [ "${DRY_RUN}" = "1" ]; then
        echo "[DRY] ${cmd}"
    else
        echo "[submit] ${cmd}"
        eval "${cmd}"
    fi
}

echo "============================================================"
echo "  Eval matrix"
echo "  families:      ${FAMILIES}"
echo "  algos:         ${ALGOS}"
echo "  tags:          ${TAGS}"
echo "  seeds:         ${SEEDS}"
echo "  trained on:    ${TRAIN_DATASET}"
echo "  eval datasets: ${EVAL_DATASETS}"
echo "  eval formats:  ${EVAL_FORMATS}"
echo "  l1 budgets:    ${EVAL_BUDGETS:-<random-N test.parquet>}"
echo "  resp_len:      ${RESP_LEN:-<eval.sh default>}"
echo "  $(date)"
echo "============================================================"

for FAMILY in ${FAMILIES}; do
    BASE_MODEL=$(base_model_for "${FAMILY}")

    # ── Base model (HF id — no seed/algo, one eval covers all comparisons) ──
    if [ "${SKIP_BASE}" != "1" ]; then
        for eval_ds in ${EVAL_DATASETS}; do
            for fmt in ${EVAL_FORMATS}; do
                # Matched-base comparison for L1: pass EVAL_DATASETS="gsm8k_l1"
                # (etc.) with EVAL_BUDGETS set to evaluate the base model on the
                # same fixed-budget prompts the L1 checkpoints see.
                if [[ "${eval_ds}" == *_l1 ]] && [ "${fmt}" = "single" ] && [ -n "${EVAL_BUDGETS}" ]; then
                    for budget in ${EVAL_BUDGETS}; do
                        submit_eval "eval-${FAMILY}-base-${eval_ds}-${fmt}-T${budget}" \
                            "${fmt}" "${BASE_MODEL}" "${eval_ds}" "${budget}"
                    done
                else
                    submit_eval "eval-${FAMILY}-base-${eval_ds}-${fmt}${RESP_SUFFIX}" "${fmt}" "${BASE_MODEL}" "${eval_ds}"
                fi
            done
        done
    fi

    # ── Trained checkpoints: |ALGOS| × |SEEDS| × |TAGS| × |EVAL_DATASETS| × |EVAL_FORMATS| ──
    for ALGO in ${ALGOS}; do
        for seed in ${SEEDS}; do
            for tag in ${TAGS}; do
                case "${tag}" in
                    *quiz*) algo_variant="${ALGO}-quiz" ;;
                    *)      algo_variant="${ALGO}-single" ;;
                esac
                prefix="${algo_variant}-${FAMILY}-${ALGO}-${tag}-s${seed}"
                if ! tarball=$(resolve_tarball "${prefix}"); then
                    echo "[MISSING] ${prefix} — skipping (fix and re-run; script is idempotent)"
                    continue
                fi
                for eval_ds in ${EVAL_DATASETS}; do
                    for fmt in ${EVAL_FORMATS}; do
                        # L1 checkpoints were trained with every prompt suffixed
                        # "Think for N tokens." (build_dataset.py --l1-augment).
                        # Evaluating them on the plain test set is out-of-
                        # distribution and disables the L1 mechanism entirely,
                        # so route single-format evals of l1* tags to the
                        # _l1-augmented test parquet instead. Quiz format has no
                        # L1 variant (L1 is single-only), so it stays plain.
                        eff_ds="${eval_ds}"
                        case "${tag}" in
                            *l1*) [ "${fmt}" = "single" ] && eff_ds="${eval_ds}_l1" ;;
                        esac
                        if [ "${eff_ds}" != "${eval_ds}" ] && [ -n "${EVAL_BUDGETS}" ]; then
                            # Fixed-budget sweep (paper-canonical L1 eval): one
                            # run per requested budget N, each on test_T<N>.parquet
                            # where EVERY prompt asks for the same N. Run names
                            # get a -T<N> suffix (parsed into the budget column
                            # by scripts/compare_all_rollouts.py).
                            for budget in ${EVAL_BUDGETS}; do
                                submit_eval "eval-${FAMILY}-${ALGO}-${tag}-s${seed}-${eff_ds}-${fmt}-T${budget}" \
                                    "${fmt}" "${tarball}" "${eff_ds}" "${budget}"
                            done
                        else
                            submit_eval "eval-${FAMILY}-${ALGO}-${tag}-s${seed}-${eff_ds}-${fmt}${RESP_SUFFIX}" "${fmt}" "${tarball}" "${eff_ds}"
                        fi
                    done
                done
            done
        done
    done
done

echo ""
echo "============================================================"
echo "  Done. Monitor with:"
echo "    condor_q"
echo "    watch -n 30 'condor_q | grep eval'"
echo ""
echo "  Results land under chtc/results/eval-*/:"
echo "    rollout_<fmt>_metrics.json      (accuracy + token-length distribution)"
echo "    rollout_<fmt>_per_prompt.csv    (per-question detail)"
echo "============================================================"
