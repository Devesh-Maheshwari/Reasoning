#!/bin/bash
# Submit all overnight training jobs — one MODELS-array entry per family,
# each fanned out to (4 base + 2 LP) variants.
#
# Run from the CHTC head node:
#   cd ~/Dynamic_Reasoning/chtc
#   bash submit_overnight_batch.sh
#
# Dry-run (print commands without submitting):
#   DRY_RUN=1 bash submit_overnight_batch.sh
#
# ─────────────────────────────────────────────────────────────────────────────
# PARAMETER REFERENCE (read this before changing anything)
# ─────────────────────────────────────────────────────────────────────────────
#
# MODELS (loaded by HuggingFace AutoModel on the execute node). Each array
# entry is "prefix|hf_model_id|lp_flag|gpu_gb":
#   prefix      run-name prefix (checkpoint tarballs slugify the full id anyway)
#   hf_model_id HuggingFace repo id
#   lp_flag     "lp"   → also submit the 2 length-penalty single runs (§5.5)
#               "nolp" → skip the LP variants (4 base runs only)
#   gpu_gb      GPU memory floor in GB. 40 fits the 1.5B models; use 80 for
#               >=2B params or large-vocab models (Gemma-2's 256k vocab / Llama-3.2-3B)
#               which OOM the ref-logprob step on a 40GB card. Threaded to the
#               .sub's require_gpus via GPU_MEM_MB so Condor only lands them on 80GB.
#
#   qwen   = Qwen/Qwen2.5-Math-1.5B-Instruct            (math-specialist base)
#   ds     = deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B  (Qwen2.5 arch, R1-distilled)
#   llama  = meta-llama/Llama-3.2-3B-Instruct           (Llama family, 128k ctx)
#   gemma  = google/gemma-2-2b-it                       (Gemma-2 family, 8k ctx)
#     qwen + ds share the Qwen2.5 architecture/tokenizer → same FSDP config.
#     llama + gemma are genuinely different families (arch + tokenizer) for the
#     cross-family generalization study. Both are NATIVELY supported by the
#     vLLM 0.7.x that ships with verl@v0.7.0 (LlamaForCausalLM / Gemma2ForCausalLM)
#     and need NO trust_remote_code — they drop straight into MODEL_PATH.
#     Both ship a chat_template, so verl's apply_chat_template works unchanged.
#     NOTE: meta-llama/* and google/gemma-2-* are GATED repos — the execute
#     node's HF_TOKEN (from .env) must have accepted their licenses first.
#
#   DEFERRED (see the commented entries in the MODELS array): Phi-3.5-mini and
#   InternLM2-Math-Plus-1.8B run through vLLM's transformers-fallback path and/or
#   need trust_remote_code; vLLM 0.7.x is known-unstable (OOM/crashes) for RL
#   rollouts on those. Enable them only after bumping vLLM to >= 0.8.2.
#
# VARIANT  controls the training-time prompt format:
#   single — one GSM8K problem per prompt, response budget = 512 tokens
#   quiz   — five GSM8K problems concatenated per prompt, shared 512-token budget
#            (~102 tok/question — the "token pressure" experiment)
#
# RESPONSE-LENGTH BUDGET (RESP_LEN = 512 for BOTH variants):
#   Intentionally tight for quiz to force the model to compress.
#   PROMPT_LEN differs:
#     single → PROMPT_LEN=1024  (one problem ~100–300 tok, plenty of headroom)
#     quiz   → PROMPT_LEN=1536  (5 problems concatenated, ~300 tok each)
#   Total context: single=1536, quiz=2048 — within every model's context window
#   above (Gemma-2's 8192 is the tightest and still has ~4x headroom).
#   DO NOT raise RESP_LEN during training; that removes the budget pressure.
#   (Eval uses a longer budget so the model can show its full output: 2048/3072.)
#
# ALGORITHM:
#   PPO  — actor + critic, adv_estimator=GAE, rollout n=1, KL in reward (coef 0.001)
#          actor lr=1e-6, critic lr=1e-5
#          BATCH: 16 (single) / 8 (quiz)  — halved vs GRPO to fit critic head
#          DISK:  request_disk=200GB      — actor+critic FSDP × 2 checkpoints
#   GRPO — actor only, adv_estimator=group, rollout n=8, KL in loss (coef 0.04)
#          actor lr=1e-6
#          BATCH: 32 (single) / 16 (quiz)
#          DISK:  request_disk=100GB
#
# LP_ALPHA (length-penalty variants):
#   0    → standard correctness-only reward: R = 1[correct] ∈ {0,1} / {0..5}
#   1.0  → penalized reward: R = 1[correct] - alpha × |y|/T
#          where T=512, alpha=1.0 so max penalty = 1 (a full correct answer)
#          This runs on variant=single only (§5.5 baseline comparison in paper).
#
# CHECKPOINT SIZE (after optimizer-state strip + KEEP_LAST=1):
#   Measured per step: actor/model=6.6 GB, actor/optim=11.5 GB (dropped),
#                      critic/model=5.8 GB, critic/optim=11.5 GB (dropped)
#   PPO  ~13 GB on /staging  (was ~62 GB = 2 steps × (6.6+11.5+5.8+11.5))
#   GRPO ~7  GB on /staging  (was ~34 GB)
#   Sizes scale with parameter count — Llama-3.2-3B is ~2x the 1.5B models,
#   so budget ~2x the /staging footprint for its checkpoints.
#
#   BEFORE SUBMITTING: free old scratch checkpoints if /staging is tight:
#     ssh $CHTC_USER@ap2001.chtc.wisc.edu
#     ls -lh /staging/$CHTC_USER/checkpoints/
#     # rm the *-scratch.tar.gz ones you've already evaluated.
#
# WALL TIME (A100-80GB, single GPU):
#   500 steps × ~24 s/step ≈ 3.5 h per job (longer for the 3B model)
#   All jobs run in parallel → done in ~4–6 h if GPUs are available immediately
#
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail
cd "$(dirname "$0")"

DRY_RUN="${DRY_RUN:-0}"
DATASET="${DATASET:-gsm8k}"

# Each entry: "prefix|hf_model_id|lp_flag|gpu_gb"  (lp_flag: "lp"|"nolp"; gpu_gb: 40|80)
MODELS=(
    "qwen|Qwen/Qwen2.5-Math-1.5B-Instruct|lp|40"
    "ds|deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B|lp|40"
    "llama|meta-llama/Llama-3.2-3B-Instruct|lp|80"
    "gemma|google/gemma-2-2b-it|lp|80"
    # ── Deferred: need trust_remote_code + a rollout smoke-test on this
    #    container (vLLM 0.12) before enabling. Uncomment once validated. ──
    # "phi|microsoft/Phi-3.5-mini-instruct|lp|80"
    # "internlm|internlm/internlm2-math-plus-1_8b|lp|40"   # best cross-family math fit; ChatML template; needs trust_remote_code
)

submit_ppo() {
    local run="$1" variant="$2" model="$3" lp="${4:-0}" gpu_gb="${5:-40}"
    local cmd="GPU_MEM_MB=$((gpu_gb*1000)) ./submit_train_ppo.sh ${run} ${variant} 1 ${DATASET} ${lp} ${model}"
    if [ "${DRY_RUN}" = "1" ]; then
        echo "[DRY] ${cmd}"
    else
        echo "[submit] ${cmd}"
        eval "${cmd}"
    fi
}

submit_grpo() {
    local run="$1" variant="$2" model="$3" lp="${4:-0}" gpu_gb="${5:-40}"
    local cmd="GPU_MEM_MB=$((gpu_gb*1000)) ./submit_train_grpo.sh ${run} ${variant} 1 ${DATASET} ${model} ${lp}"
    if [ "${DRY_RUN}" = "1" ]; then
        echo "[DRY] ${cmd}"
    else
        echo "[submit] ${cmd}"
        eval "${cmd}"
    fi
}

# Accumulates every run-name we submit, for the count + per-job log listing.
RUNS=()

submit_model() {
    local prefix="$1" model="$2" lp="$3" gpu_gb="${4:-40}"
    echo ""
    echo "--- ${model}  (require >= ${gpu_gb}GB GPU) ---"

    # Standard (no LP): single and quiz, both algorithms
    submit_ppo  "${prefix}-ppo-single"  single "${model}" 0 "${gpu_gb}"
    submit_ppo  "${prefix}-ppo-quiz"    quiz   "${model}" 0 "${gpu_gb}"
    submit_grpo "${prefix}-grpo-single" single "${model}" 0 "${gpu_gb}"
    submit_grpo "${prefix}-grpo-quiz"   quiz   "${model}" 0 "${gpu_gb}"
    RUNS+=("${prefix}-ppo-single" "${prefix}-ppo-quiz" \
           "${prefix}-grpo-single" "${prefix}-grpo-quiz")

    # LP variants: single only (§5.5 baseline)
    if [ "${lp}" = "lp" ]; then
        submit_ppo  "${prefix}-ppo-single-lp"  single "${model}" 1.0 "${gpu_gb}"
        submit_grpo "${prefix}-grpo-single-lp" single "${model}" 1.0 "${gpu_gb}"
        RUNS+=("${prefix}-ppo-single-lp" "${prefix}-grpo-single-lp")
    fi
}

echo "============================================================"
echo "  Overnight batch — training runs on ${DATASET}"
echo "  $(date)"
echo "============================================================"

for entry in "${MODELS[@]}"; do
    IFS='|' read -r prefix model lp gpu_gb <<< "${entry}"
    submit_model "${prefix}" "${model}" "${lp}" "${gpu_gb}"
done

echo ""
echo "============================================================"
echo "  Submitted ${#RUNS[@]} jobs. Monitor with:"
echo "    condor_q"
echo "    watch -n 30 condor_q"
echo ""
echo "  Per-job logs:"
for run in "${RUNS[@]}"; do
    echo "    tail -f logs/${run}/job.out"
done
echo ""
echo "  Expected finish: ~$(date -d '+6 hours' 2>/dev/null || date -v+6H 2>/dev/null || echo '6 hours from now')"
echo "  Checkpoints will appear under /staging/${CHTC_USER:-\$CHTC_USER}/checkpoints/"
echo "============================================================"
