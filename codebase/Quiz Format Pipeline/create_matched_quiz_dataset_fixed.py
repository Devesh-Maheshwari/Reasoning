#!/usr/bin/env python3

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve each question independently. "
    "Show your reasoning step-by-step for each question. "
    "At the end, provide your final answer for each question in the specified format."
)

PER_QUESTION_SUFFIX = (
    "Please reason step by step, and put your final answer within \\boxed{} ."
)


def sanitize_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text)
    text = (
        text.replace("'", "'")
            .replace("'", "'")
            .replace(""", '"')
            .replace(""", '"')
            .replace("''", '"')
            .replace("''", '"')
    )
    return text.strip()


def extract_question_text(prompt_obj: Any) -> str:
    if hasattr(prompt_obj, "tolist"):
        prompt_obj = prompt_obj.tolist()

    if isinstance(prompt_obj, list) and len(prompt_obj) > 0:
        first = prompt_obj[0]
        if isinstance(first, dict):
            text = first.get("content", "")
        else:
            text = str(first)
    elif isinstance(prompt_obj, dict):
        text = prompt_obj.get("content", "")
    else:
        text = str(prompt_obj)

    text = sanitize_text(text)
    if text.endswith(PER_QUESTION_SUFFIX):
        text = text[: -len(PER_QUESTION_SUFFIX)].rstrip()
    return text


def build_user_content(quiz_questions: List[str]) -> str:
    """Build user content with clear structure and consistent formatting."""
    lines = ["Answer the following questions.\n"]

    # Add questions
    for i, q in enumerate(quiz_questions, 1):
        lines.append(f"Question {i}: {sanitize_text(q)}\n")

    # Add format instructions
    lines.append("\nReturn your final answers exactly in this format:")
    for i in range(1, len(quiz_questions) + 1):
        lines.append(f"Question {i}: \\boxed{{...}}")

    return "\n".join(lines).strip()


def safe_get_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def build_quiz_entry(rows: List[pd.Series], quiz_idx: int, original_indices: List[int]) -> Dict[str, Any]:
    quiz_questions = []
    quiz_answers = []
    quiz_ground_truths = []

    for row in rows:
        quiz_questions.append(extract_question_text(row["prompt"]))
        extra_info = safe_get_dict(row.get("extra_info", {}))
        reward_model = safe_get_dict(row.get("reward_model", {}))
        quiz_answers.append(extra_info.get("answer", ""))
        quiz_ground_truths.append(reward_model.get("ground_truth", ""))

    # Derive data_source from the source rows instead of hardcoding one.
    # The single-format input rows already carry the correct per-dataset id
    # (openai/gsm8k, hiyouga/math12k, ...) set by scripts/build_dataset.py's
    # adapters; suffixing with "_quiz_matched" keeps quiz metrics separate
    # from single-run metrics in verl's val-core/<data_source>/... naming.
    # Backward compatible: for gsm8k input this derives the SAME
    # "openai/gsm8k_quiz_matched" label the old hardcoded value produced, so
    # existing gsm8k wandb series are unaffected — math12k/math500/svamp now
    # get their own labels instead of being mislabeled as gsm8k.
    sources = {
        str(row["data_source"])
        for row in rows
        if isinstance(row.get("data_source"), str) and row.get("data_source")
    }
    if len(sources) == 1:
        quiz_data_source = f"{sources.pop()}_quiz_matched"
    else:  # missing or mixed sources: keep the legacy label rather than guess
        quiz_data_source = "openai/gsm8k_quiz_matched"

    entry = {
        "data_source": quiz_data_source,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_content(quiz_questions)},
        ],
        "ability": "math",
        "reward_model": {
            "ground_truths": quiz_ground_truths,
            "style": "rule",
        },
        "extra_info": {
            "answers": quiz_answers,
            "ground_truths": quiz_ground_truths,
            "num_questions": len(rows),
            "original_indices": original_indices,
            "quiz_index": quiz_idx,
            "questions": quiz_questions,
        },
    }
    return entry


def create_matched_quiz_dataset(
    input_path: str = "/home/dmaheshwar22/data/gsm8k_base/test.parquet",
    output_path: str = "/home/dmaheshwar22/data/gsm8k_quiz_matched_fixed/test.parquet",
    questions_per_quiz: int = 5,
    include_remainder: bool = False,
) -> pd.DataFrame:
    df = pd.read_parquet(input_path)
    total_questions = len(df)

    quizzes = []
    question_idx = 0

    num_complete_quizzes = total_questions // questions_per_quiz
    remaining_questions = total_questions % questions_per_quiz

    for quiz_idx in range(num_complete_quizzes):
        rows = []
        original_indices = []
        for _ in range(questions_per_quiz):
            rows.append(df.iloc[question_idx])
            original_indices.append(question_idx)
            question_idx += 1
        quizzes.append(build_quiz_entry(rows, quiz_idx, original_indices))

    if include_remainder and remaining_questions > 0:
        rows = []
        original_indices = []
        while question_idx < total_questions:
            rows.append(df.iloc[question_idx])
            original_indices.append(question_idx)
            question_idx += 1
        quizzes.append(build_quiz_entry(rows, len(quizzes), original_indices))

    quiz_df = pd.DataFrame(quizzes)

    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    quiz_df.to_parquet(output_path, index=False)

    mapping = {
        "total_original_questions": total_questions,
        "total_quizzes": len(quiz_df),
        "questions_per_quiz": questions_per_quiz,
        "questions_not_included": 0 if include_remainder else remaining_questions,
        "quiz_to_original_indices": {
            f"quiz_{i}": quiz_df.iloc[i]["extra_info"]["original_indices"]
            for i in range(len(quiz_df))
        },
    }

    mapping_path = output_dir / "question_mapping.json"
    with open(mapping_path, "w") as f:
        json.dump(mapping, f, indent=2)

    print(f"Saved quiz parquet to: {output_path}")
    print(f"Saved mapping to: {mapping_path}")

    # Print sample prompt for verification
    print("\n=== Sample Prompt ===")
    print(json.dumps(quiz_df.iloc[0]["prompt"], indent=2))

    return quiz_df


if __name__ == "__main__":
    create_matched_quiz_dataset()
