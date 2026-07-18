#!/bin/bash
# Submit the data-prep job for one dataset to CHTC.
#
# Usage:
#   ./submit_prepare_data.sh [run-name]              # defaults to gsm8k
#   DATASET=math12k ./submit_prepare_data.sh
#   DATASET=math500 ./submit_prepare_data.sh
#   DATASET=svamp   ./submit_prepare_data.sh

set -euo pipefail
cd "$(dirname "$0")"

# shellcheck disable=SC1091
source .env

DATASET="${DATASET:-gsm8k}"
RUN_NAME="${1:-prep-${DATASET}-$(date +%Y%m%d-%H%M%S)}"

RUN_DIR="results/${RUN_NAME}"
LOG_DIR="logs/${RUN_NAME}"
mkdir -p "${RUN_DIR}" "${LOG_DIR}"

cp .env             "${RUN_DIR}/.env"
cp prepare_data.sh  "${RUN_DIR}/prepare_data.sh"

# Pass DATASET as an arg (same pattern as eval submit).
condor_submit prepare_data.sub \
    results_dir="${RUN_DIR}" \
    log_dir="${LOG_DIR}" \
    dataset="${DATASET}"

echo ""
echo "==> submitted prep-data."
echo "    DATASET:    ${DATASET}"
echo "    run-name:   ${RUN_NAME}"
echo "    watch:      condor_q  /  tail -f $(pwd)/${LOG_DIR}/job.out"
echo "    on success: /staging/${CHTC_USER}/datasets/${DATASET}/{single,quiz}/{train,test}.parquet"
