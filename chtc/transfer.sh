#!/bin/bash
# Package the local repo and ship it to CHTC.
#
#   1. tar the repo (minus git / venv / caches / large outputs) into
#      <repo>.tar.gz
#   2. scp the tarball to /staging/$CHTC_USER/
#   3. rsync chtc/ and rebuttal/ to ~/<repo>/ on the head node so submit
#      scripts and rebuttal sweep drivers are immediately runnable there.
#
# Run from anywhere; this script cd's to the repo root on its own.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_NAME="$(basename "${REPO_ROOT}")"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/.env"
: "${CHTC_USER:?CHTC_USER is unset; edit chtc/.env}"

HOST="ap2001.chtc.wisc.edu"

# tar needs to see the repo as a sibling directory, so cd to the parent.
cd "$(dirname "${REPO_ROOT}")"

echo "==> creating tarball ${REPO_NAME}.tar.gz"
tar \
    --exclude='.git' \
    --exclude='.venv' \
    --exclude='__pycache__' \
    --exclude='.pytest_cache' \
    --exclude='.ruff_cache' \
    --exclude='chtc/.env' \
    --exclude='chtc/results' \
    --exclude='chtc/logs' \
    --exclude='results/grpo_checkpoints' \
    --exclude='results/runs' \
    --exclude='wandb' \
    --exclude='hf_cache' \
    --exclude='hf_home' \
    --exclude='model_cache' \
    --exclude='*.ckpt' \
    --exclude='.DS_Store' \
    -czf "${REPO_NAME}.tar.gz" "${REPO_NAME}"

echo "==> scp tarball to /staging/${CHTC_USER}/"
scp "${REPO_NAME}.tar.gz" "${CHTC_USER}@${HOST}:/staging/${CHTC_USER}/"

echo "==> ensure ~/${REPO_NAME} exists on head node"
ssh "${CHTC_USER}@${HOST}" "mkdir -p ~/${REPO_NAME}"

echo "==> rsync chtc/ to ~/${REPO_NAME}/chtc/"
rsync -avz "${REPO_NAME}/chtc" "${CHTC_USER}@${HOST}:~/${REPO_NAME}/"

echo "==> rsync rebuttal/ to ~/${REPO_NAME}/rebuttal/"
rsync -avz "${REPO_NAME}/rebuttal" "${CHTC_USER}@${HOST}:~/${REPO_NAME}/"

rm "${REPO_NAME}.tar.gz"
echo ""
echo "==> done."
echo "    next: ssh ${CHTC_USER}@${HOST}"
echo "          cd ~/${REPO_NAME}/chtc"
echo "          ./submit_train_grpo.sh <run-name> <single|quiz>"
