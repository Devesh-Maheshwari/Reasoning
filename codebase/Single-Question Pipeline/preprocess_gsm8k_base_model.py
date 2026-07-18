#!/usr/bin/env python3
"""
Preprocess GSM8K for BASE models (no chat template)
Outputs plain text prompts that work with Qwen2.5-Math-1.5B base model
"""

import argparse
import os
import re
import datasets


def extract_solution(solution_str):
    """Extract numerical answer from GSM8K solution"""
    solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
    assert solution is not None, f"Could not extract solution from: {solution_str}"
    final_solution = solution.group(0)
    final_solution = final_solution.split("#### ")[1].replace(",", "")
    return final_solution


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dataset_path", default=None, type=str)
    parser.add_argument("--local_save_dir", default="~/data/gsm8k_base",
                        help="Save directory for preprocessed dataset")

    args = parser.parse_args()
    local_dataset_path = args.local_dataset_path
    local_save_dir = os.path.expanduser(args.local_save_dir)

    data_source = "openai/gsm8k"

    if local_dataset_path is not None:
        dataset = datasets.load_dataset(local_dataset_path, "main")
    else:
        dataset = datasets.load_dataset(data_source, "main")

    train_dataset = dataset["train"]
    test_dataset = dataset["test"]

    # For BASE models: use simple instruction that asks for \boxed{} format
    # This matches what Qwen2.5-Math BASE model was trained on
    instruction_following = r'Please reason step by step, and put your final answer within \boxed{} .'

    def make_map_fn(split):
        def process_fn(example, idx):
            question_raw = example.pop("question")

            # Plain text prompt (NO chat template for BASE model)
            question_with_instruction = question_raw + " " + instruction_following

            answer_raw = example.pop("answer")
            solution = extract_solution(answer_raw)

            data = {
                "data_source": data_source,
                    "prompt": [
                    {"role": "user", "content": question_with_instruction}
                ],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": solution},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": answer_raw,
                    "question": question_raw,
                },
            }
            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)

    # Create save directory
    os.makedirs(local_save_dir, exist_ok=True)

    # Save datasets
    train_path = os.path.join(local_save_dir, "train.parquet")
    test_path = os.path.join(local_save_dir, "test.parquet")

    train_dataset.to_parquet(train_path)
    test_dataset.to_parquet(test_path)

    print(f"✅ Preprocessed GSM8K for BASE models")
    print(f"   Train: {train_path} ({len(train_dataset)} samples)")
    print(f"   Test:  {test_path} ({len(test_dataset)} samples)")
    print(f"\nPrompt format: Plain text (no chat template)")
    print(f"Instruction: '{instruction_following}'")
