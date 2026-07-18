#!/bin/bash

# Fixed Matched Quiz Rollout Script
# Addresses repetition issues with improved parameters

echo "=================================================="
echo "Running FIXED Matched Quiz Rollout"
echo "Dataset: 263 quizzes (1315 questions from base test set)"
echo "Improvements:"
echo "  - Increased prompt_length: 512 -> 768"
echo "  - Increased response_length: 2048 -> 3072"
echo "  - Reduced max_num_seqs: 128 -> 64"
echo "=================================================="

python -m verl.trainer.main_generation_server \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=8 \
    data.train_files=$HOME/data/gsm8k_quiz_matched_fixed/test.parquet \
    +data.output_path=$HOME/eval_outputs/gsm8k_quiz_matched_rollout_fixed.parquet \
    data.prompt_key=prompt \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-Math-1.5B-Instruct \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.temperature=0 \
    actor_rollout_ref.rollout.prompt_length=768 \
    actor_rollout_ref.rollout.response_length=3072 \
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

echo ""
echo "=================================================="
echo "Rollout completed!"
echo "Output: $HOME/eval_outputs/gsm8k_quiz_matched_rollout_fixed.parquet"
echo "=================================================="
