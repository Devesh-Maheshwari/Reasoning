#!/bin/bash
# Submit an eval job (rollout + scoring) to CHTC.
#
# Usage:
#   ./submit_eval.sh <run-name> <single|quiz> <model_or_ckpt> [dataset] [resp_len] [n_gold_budget]
#
#   run-name        identifier for this eval run (e.g. "eval-grpo-quiz-on-math500")
#   variant         single | quiz   (which test format)
#   model_or_ckpt   HF id (Qwen/Qwen2.5-Math-1.5B-Instruct), an absolute
#                   path, or a /staging tarball name like
#                   "grpo-quiz-scratch.tar.gz"
#   dataset         gsm8k | math12k | math500 | svamp, optionally with an
#                   _l1 suffix (gsm8k_l1, ...) for the L1-augmented test set
#                   ("Think for N tokens." prompts). Default: gsm8k.
#                   Determines which /staging/$USER/datasets/<DS>/<VAR>/test.parquet
#                   is loaded.
#   resp_len        OPTIONAL response-length cap override. Empty => eval.sh
#                   default (variant/dataset-specific). Pass e.g. 1024 / 2048
#                   to compare the same checkpoint at multiple budgets.
#   n_gold_budget   OPTIONAL L1 fixed thinking budget N. Loads
#                   test_T<N>.parquet (all prompts request the SAME N) instead
#                   of test.parquet — one eval per N gives one point on the
#                   L1 accuracy-vs-budget curve (arxiv 2503.04697 Fig. 2).
#                   Requires an _l1 dataset + single format.

set -euo pipefail
cd "$(dirname "$0")"

# shellcheck disable=SC1091
source .env

RUN_NAME="${1:?usage: $0 <run-name> <single|quiz> <model_or_ckpt> [dataset] [resp_len] [n_gold_budget]}"
VARIANT="${2:?usage: $0 <run-name> <single|quiz> <model_or_ckpt> [dataset] [resp_len] [n_gold_budget]}"
MODEL_ARG="${3:?usage: $0 <run-name> <single|quiz> <model_or_ckpt> [dataset] [resp_len] [n_gold_budget]}"
DATASET="${4:-gsm8k}"
RESP_LEN="${5:-}"
N_GOLD_BUDGET="${6:-}"

case "${VARIANT}" in
    single|quiz) ;;
    *) echo "ERROR: variant must be 'single' or 'quiz'"; exit 1 ;;
esac
case "${DATASET}" in
    gsm8k|math12k|math500|svamp|gsm8k_l1|math12k_l1|math500_l1|svamp_l1) ;;
    *) echo "ERROR: dataset must be one of: gsm8k math12k math500 svamp (optionally with _l1 suffix)"; exit 1 ;;
esac
if [ -n "${N_GOLD_BUDGET}" ] && [ "${N_GOLD_BUDGET}" != "-" ]; then
    if [[ "${DATASET}" != *_l1 ]] || [ "${VARIANT}" != "single" ]; then
        echo "ERROR: n_gold_budget requires an _l1 dataset and the single format"
        echo "       (test_T<N>.parquet only exists for L1-augmented single sets)"
        exit 1
    fi
fi

RUN_DIR="results/${RUN_NAME}"
LOG_DIR="logs/${RUN_NAME}"
mkdir -p "${RUN_DIR}" "${LOG_DIR}"

cp .env    "${RUN_DIR}/.env"
cp eval.sh "${RUN_DIR}/eval.sh"

# "-" sentinels for unset optionals: condor's `arguments` line drops empty
# $(vars), which would shift the positional args eval.sh receives.
condor_submit eval.sub \
    results_dir="${RUN_DIR}" \
    log_dir="${LOG_DIR}" \
    variant="${VARIANT}" \
    model_arg="${MODEL_ARG}" \
    dataset="${DATASET}" \
    resp_len="${RESP_LEN:--}" \
    budget="${N_GOLD_BUDGET:--}"

echo ""
echo "==> submitted."
echo "    run-name:  ${RUN_NAME}"
echo "    variant:   ${VARIANT}"
echo "    dataset:   ${DATASET}"
echo "    model:     ${MODEL_ARG}"
echo "    resp_len:  ${RESP_LEN:-<default>}"
echo "    n_gold:    ${N_GOLD_BUDGET:-<default test.parquet>}"
echo "    watch:     condor_q  /  tail -f $(pwd)/${LOG_DIR}/job.out"
echo "    artifacts: $(pwd)/${RUN_DIR}/{rollout_${VARIANT}.parquet,*_metrics.json,*_per_prompt.csv}"
