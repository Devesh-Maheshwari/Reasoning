#!/bin/bash
#
# Evaluate GSM8K rollouts using verl's built-in math_reward function
# Usage: ./evaluate_gsm8k_rollout.sh <rollout.parquet> [output.json]
#

set -e

INPUT_FILE="${1:-$HOME/eval_outputs/gsm8k_single_rollout.parquet}"
OUTPUT_FILE="${2:-$HOME/eval_outputs/gsm8k_evaluation_results.json}"

echo "==================================================================="
echo "  GSM8K Rollout Evaluation"
echo "==================================================================="
echo "Input:  $INPUT_FILE"
echo "Output: $OUTPUT_FILE"
echo ""

python3 << EOF
import pandas as pd
import json
from datetime import datetime
from tqdm import tqdm

# Import verl's built-in MATH reward function (handles \boxed{} format)
from verl.utils.reward_score.math_verify import compute_score

print("Loading rollout data...")
df = pd.read_parquet("$INPUT_FILE")

print(f"Total samples: {len(df)}")
print("Evaluating...")

correct = 0
total = 0
no_answer = 0

for idx in tqdm(range(len(df))):
    # Get response
    response_array = df['responses'].iloc[idx]
    if len(response_array) == 0:
        no_answer += 1
        continue

    response_text = response_array[0]

    # Get ground truth
    ground_truth = df['reward_model'].iloc[idx]['ground_truth']

    # Evaluate using verl's built-in function
    score = compute_score(response_text, ground_truth)

    total += 1
    if score > 0.5:
        correct += 1

accuracy = (correct / total * 100) if total > 0 else 0

results = {
    'evaluation_time': datetime.now().isoformat(),
    'input_file': "$INPUT_FILE",
    'output_file': "$OUTPUT_FILE",
    'total_samples': len(df),
    'evaluated_samples': total,
    'correct_answers': correct,
    'wrong_answers': total - correct,
    'no_answer_extracted': no_answer,
    'accuracy_percent': round(accuracy, 2),
    'reward_function': 'verl.utils.reward_score.math_verify.compute_score'
}

print(f"\n{'='*70}")
print(f"  Evaluation Results")
print(f"{'='*70}")
print(f"Total samples:      {results['total_samples']}")
print(f"Evaluated:          {results['evaluated_samples']}")
print(f"Correct:            {results['correct_answers']}")
print(f"Wrong:              {results['wrong_answers']}")
print(f"No answer:          {results['no_answer_extracted']}")
print(f"\n>>> ACCURACY: {results['accuracy_percent']}%")
print(f"{'='*70}")

with open("$OUTPUT_FILE", 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to: $OUTPUT_FILE")
EOF

echo ""
echo "=== Evaluation complete! ==="
