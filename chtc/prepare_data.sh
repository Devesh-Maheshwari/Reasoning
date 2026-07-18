#!/bin/bash
# One-shot prep job — builds single+quiz parquets for ANY supported
# dataset (GSM8K, math12k, MATH-500, SVAMP) using
# scripts/build_dataset.py, then pushes to /staging.
#
# Output layout:
#   /staging/$CHTC_USER/datasets/<DATASET>/single/{train,test}.parquet
#   /staging/$CHTC_USER/datasets/<DATASET>/quiz/{train,test}.parquet
#                                                  ^ "test" only for math500
#
# L1-augmented variant: pass a DATASET ending in "_l1" (e.g. gsm8k_l1).
# The script strips the suffix, runs build_dataset.py with --l1-augment,
# and stages to /staging/.../datasets/<base>_l1/single/{train,test}.parquet
# (no quiz; L1 is single-only).
#
# Args (env vars):
#   DATASET    gsm8k | math12k | ... | gsm8k_l1 | math12k_l1 | ...
#              (default: gsm8k)
#   L1_N_MIN   lower bound for n_gold sampling when DATASET ends in _l1
#              (default: 64)
#   L1_N_MAX   upper bound for n_gold sampling when DATASET ends in _l1.
#              Default: UNSET — build_dataset.py then resolves the correct
#              per-dataset value (DATASET_L1_DEFAULT_N_MAX: 512 for
#              gsm8k/svamp, 1024 for math12k/math500), matching each
#              dataset's trained RESP_LEN in train_ppo.sh/train_grpo.sh.
#              (A previous hardcoded default of 512 here silently capped
#              math12k L1 budgets at 512 while training assumed 1024 —
#              see the L1_ALPHA scale-coupling note in train_grpo.sh.)
#   L1_SEED    seed for the n_gold RNG (default: 0)
#
# CPU-only. ~5-10 min wall time depending on dataset.

set -euo pipefail

# shellcheck disable=SC1091
source .env

DATASET="${1:-${DATASET:-gsm8k}}"
echo "DATASET: ${DATASET}"

# Detect L1-augmented build request (DATASET ending in _l1).
L1_AUGMENT=0
SOURCE_DATASET="${DATASET}"
if [[ "${DATASET}" == *_l1 ]]; then
    L1_AUGMENT=1
    SOURCE_DATASET="${DATASET%_l1}"
    L1_N_MIN="${L1_N_MIN:-64}"
    L1_N_MAX="${L1_N_MAX:-}"   # empty => build_dataset.py per-dataset default
    L1_SEED="${L1_SEED:-0}"
    echo "==> L1-augment mode: source=${SOURCE_DATASET}, n_gold ~ U[${L1_N_MIN}, ${L1_N_MAX:-auto(per-dataset)}], seed=${L1_SEED}"
fi

export USER="${CHTC_USER:-runner}"
export LOGNAME="${USER}"

INITIAL_PWD=$(pwd)
echo "INITIAL_PWD: ${INITIAL_PWD}"

export HOME=$_CONDOR_SCRATCH_DIR
export HF_HOME=$_CONDOR_SCRATCH_DIR/hf_home
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export XDG_CACHE_HOME=$_CONDOR_SCRATCH_DIR/xdg_cache

REPO=Dynamic_Reasoning
echo "==> fetching code from /staging/${CHTC_USER}/${REPO}.tar.gz"
cp "/staging/${CHTC_USER}/${REPO}.tar.gz" .
tar -xzf "${REPO}.tar.gz"; rm "${REPO}.tar.gz"
cd "${REPO}"

echo "==> pip install -e ."
pip install -e . --quiet

if [ -n "${HF_TOKEN:-}" ]; then hf auth login --token "${HF_TOKEN}" || true; fi

# Build into scratch first, then push to /staging.
LOCAL_OUT="$_CONDOR_SCRATCH_DIR/datasets/${DATASET}"
mkdir -p "${LOCAL_OUT}"

if [ "${L1_AUGMENT}" = "1" ]; then
    echo "==> building ${SOURCE_DATASET} (L1-augmented) via scripts/build_dataset.py"
    # --l1-n-max is passed ONLY when explicitly set; otherwise build_dataset.py
    # resolves the per-dataset default (512 gsm8k/svamp, 1024 math12k/math500)
    # so the budget range always matches the trained RESP_LEN.
    python scripts/build_dataset.py \
        --dataset "${SOURCE_DATASET}" \
        --out-dir "${LOCAL_OUT}" \
        --l1-augment \
        --l1-n-min "${L1_N_MIN}" \
        ${L1_N_MAX:+--l1-n-max "${L1_N_MAX}"} \
        --l1-seed "${L1_SEED}"
else
    echo "==> building ${DATASET} via scripts/build_dataset.py"
    python scripts/build_dataset.py \
        --dataset "${DATASET}" \
        --out-dir "${LOCAL_OUT}"
fi

# --- Push to /staging ---
STAGING_BASE="/staging/${CHTC_USER}/datasets/${DATASET}"
mkdir -p "${STAGING_BASE}/single" "${STAGING_BASE}/quiz"
# cp every parquet that exists (some datasets have only test split)
for variant in single quiz; do
    if [ -d "${LOCAL_OUT}/${variant}" ]; then
        for f in "${LOCAL_OUT}/${variant}"/*.parquet; do
            [ -f "${f}" ] || continue
            cp -v "${f}" "${STAGING_BASE}/${variant}/"
        done
    fi
done

# Quick sanity: row counts on the staged copies.
python - <<PY
import pandas as pd
from pathlib import Path
base = Path("${STAGING_BASE}")
for variant in ("single", "quiz"):
    d = base / variant
    if not d.is_dir():
        continue
    for f in sorted(d.glob("*.parquet")):
        n = len(pd.read_parquet(f))
        print(f"  {f.relative_to(base.parent)}  :  {n} rows")
PY

echo ""
echo "==> done. Datasets staged under ${STAGING_BASE}/."
echo "    Train scripts pull this via DATASET=${DATASET} env var."
