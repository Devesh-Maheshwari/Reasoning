set -e

# Step 1: Generate rollouts
echo "=== Generating rollouts for GSM8K test set ==="
python -m verl.trainer.main_generation_server \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=8 \
    data.train_files=$HOME/data/gsm8k_base/test.parquet \
    +data.output_path=$HOME/eval_outputs/gsm8k_rollout.parquet \
    data.prompt_key=prompt \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-Math-1.5B-Instruct \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.temperature=0 \
    actor_rollout_ref.rollout.prompt_length=1024 \
    actor_rollout_ref.rollout.response_length=2048 \
    actor_rollout_ref.rollout.do_sample=False \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.65 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.dtype=float16 \
    actor_rollout_ref.rollout.max_num_seqs=64 \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.rollout.enforce_eager=True

echo ""
echo "=== Rollouts saved to: $HOME/eval_outputs/gsm8k_rollout.parquet ==="
echo ""

# Step 2: Evaluate the rollouts
echo "=== Evaluating rollouts against ground truth ==="
bash evaluate_gsm8k_rollout.sh \
    $HOME/eval_outputs/gsm8k_rollout.parquet \
    $HOME/eval_outputs/gsm8k_evaluation_results.json

echo ""
echo "=== Evaluation complete! ==="




